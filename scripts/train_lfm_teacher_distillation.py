"""Distill Liquid AI extraction and decision teachers into the compact LoRA student."""

import argparse
import json
import random
import time
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path

import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from peft import LoraConfig, get_peft_model
from safetensors.torch import load_file, save_file
from torch.nn.utils.rnn import pad_sequence
from transformers import AutoModel, AutoModelForCausalLM, AutoTokenizer, LogitsProcessor

from prepare_answerability_field_loss import REVISION, records, release
from train_answerability_field_loss import date_ranges, numeric_spans
from uso.compact import CompactModel, checkpoint_config, encode


COLUMNS = ["id", "document", "question", "primitive", "options"]
TYPES = {"string": "string", "number": "integer", "float": "number", "date": "string"}
TARGETS = ["q_proj", "k_proj", "v_proj", "in_proj", "out_proj"]
END_LIMIT = 40


class Student(CompactModel):
    def __init__(self):
        super().__init__("cuda")
        self.backbone = get_peft_model(
            self.backbone,
            LoraConfig(r=8, lora_alpha=16, lora_dropout=0.05, target_modules=TARGETS),
        )

    def token_features(self, examples):
        sequences = [torch.as_tensor(e[0]) for e in examples]
        tokens = pad_sequence(sequences, batch_first=True,
                              padding_value=self.tokenizer.eos_token_id).cuda()
        lengths = torch.tensor([len(s) for s in sequences], device=tokens.device)
        mask = torch.arange(tokens.size(1), device=tokens.device) < lengths[:, None]
        return self.backbone(input_ids=tokens, attention_mask=mask,
                             use_cache=False).last_hidden_state


def encode_input(student, row, limit):
    kind = row["primitive"]
    schema = {"type": "boolean" if kind in {"bool", "noul"} else kind,
              "instructions": row["question"]}
    if kind == "enum":
        schema["options"] = row["options"]
    doc = row["document"]
    source = None
    if kind == "date":
        source = sorted(date_ranges(doc))
    if kind in {"number", "float"}:
        source = numeric_spans(doc, schema)
    try:
        return encode(student.tokenizer, {"document": doc, "schema": schema}, limit,
                      source_spans=source)
    except ValueError as exc:
        if str(exc) != f"Input exceeds {limit} tokens":
            raise
        return None


class ConstrainedTeacher(LogitsProcessor):
    """Record the conditional distribution along each teacher-selected legal path."""

    def __init__(self, paths, eos):
        self.paths = paths
        self.eos = eos
        self.active = [list(range(len(row))) for row in paths]
        self.plans = [[] for _ in paths]
        self.selected = [None] * len(paths)
        self.depth = 0

    def __call__(self, input_ids, scores):
        filtered = torch.full_like(scores, -torch.inf)
        for index, active in enumerate(self.active):
            if not active:
                filtered[index, self.eos] = 0
                continue
            groups = defaultdict(list)
            for value_index in active:
                groups[self.paths[index][value_index][self.depth]].append(value_index)
            tokens = list(groups)
            logits = scores[index, tokens].float()
            filtered[index, tokens] = logits
            winner = tokens[int(logits.argmax())]
            if len(tokens) > 1:
                self.plans[index].append((list(groups.values()), logits.log_softmax(0)))
            if winner == self.eos:
                self.selected[index] = groups[winner][0]
                self.active[index] = []
            else:
                self.active[index] = groups[winner]
        self.depth += 1
        return filtered


class Teachers:
    def __init__(self, extract, decider):
        self.tokenizer = AutoTokenizer.from_pretrained(extract, local_files_only=True)
        self.tokenizer.padding_side = "left"
        self.extract = AutoModelForCausalLM.from_pretrained(
            extract, torch_dtype=torch.bfloat16, local_files_only=True,
        ).cuda().eval()
        self.decider = AutoModel.from_pretrained(
            decider, trust_remote_code=True, torch_dtype=torch.bfloat16, local_files_only=True,
        ).cuda().eval()

    @torch.no_grad()
    def extract_plans(self, rows, values):
        prompts = []
        suffixes = []
        for row, legal in zip(rows, values, strict=True):
            kind = row["primitive"]
            prop = {"type": [TYPES[kind], "null"], "description": row["question"]}
            if kind == "date":
                prop["format"] = "date"
            schema = {"type": "object", "properties": {"value": prop}, "required": ["value"]}
            messages = [
                {"role": "system", "content": "Return data as a JSON object with the following schema. "
                 "Use only evidence from the document. Return null when the answer is missing.\n"
                 + json.dumps(schema, ensure_ascii=False)},
                {"role": "user", "content": row["document"]},
            ]
            prompts.append(self.tokenizer.apply_chat_template(
                messages, tokenize=False, add_generation_prompt=True,
            ) + '{"value":')
            suffixes.extend(" " + json.dumps(v, ensure_ascii=False, allow_nan=False) + "}"
                            for v in legal)
        encoded = iter(self.tokenizer(suffixes, add_special_tokens=False)["input_ids"])
        eos = self.tokenizer.eos_token_id
        paths = []
        kept = []
        for legal in values:
            indexes, seqs = [], []
            for j in range(len(legal)):
                tokens = next(encoded)
                if len(tokens) <= END_LIMIT and eos not in tokens:
                    indexes.append(j)
                    seqs.append([*tokens, eos])
            kept.append(indexes)
            paths.append(seqs)
        proc = ConstrainedTeacher(paths, eos)
        inputs = self.tokenizer(prompts, return_tensors="pt", padding=True,
                                add_special_tokens=False).to("cuda")
        self.extract.generate(
            **inputs, do_sample=False, max_new_tokens=END_LIMIT+1, use_cache=True,
            logits_processor=[proc], pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=eos,
        )
        if any(v is None for v in proc.selected):
            raise RuntimeError("The constrained teacher did not finish a legal value")
        return [
            ([( [[indexes[i] for i in g] for g in groups], logp)
              for groups, logp in plans], indexes[chosen])
            for indexes, plans, chosen in zip(kept, proc.plans, proc.selected, strict=True)
        ]

    @torch.no_grad()
    def targets(self, batch):
        requests, by_value, extraction = [], [], []
        for index, (row, example) in enumerate(batch):
            groups = defaultdict(list)
            for j, value in enumerate(example[2]):
                groups[value].append(j)
            legal = list(groups)
            by_value.append(list(groups.values()))
            kind, question = row["primitive"], row["question"]
            if kind in TYPES:
                q = {"type": "noul", "instructions":
                     f"Does this document contain a supported {kind} answer to this question? {question}"}
                extraction.append((index, row, legal))
            elif kind == "noul":
                q = {"type": "noul", "instructions": question}
            else:
                def meaning(value):
                    if value is None:
                        return "The document does not establish an answer"
                    if type(value) is bool:
                        return "The document supports yes or true" if value else "The document supports no or false"
                    return str(value)

                q = {"type": "choice", "instructions": question,
                     "criteria": {f"value_{j}": meaning(v) for j, v in enumerate(legal)}}
            requests.append((row["document"], {"field": q}))
        predictions = self.decider.system_one_batch(requests)
        plans, chosen = [], [None] * len(batch)
        for index, (answer, groups) in enumerate(zip(predictions, by_value, strict=True)):
            answer = answer["answers"]["field"]
            kind = batch[index][0]["primitive"]
            if kind in TYPES:
                binary = [groups[0], [i for g in groups[1:] for i in g]]
                probs = [1 - answer["noul"], answer["noul"]]
                plans.append([(binary, log_prob(probs), 0.25)] if binary[1] else [])
                chosen[index] = 0
            elif kind == "noul":
                values = list(dict.fromkeys(batch[index][1][2]))
                probs = [0 if v is None else answer["noul"] if v else 1-answer["noul"]
                         for v in values]
                plans.append([(groups, log_prob(probs), 1.0)])
                chosen[index] = values[max(range(len(probs)), key=probs.__getitem__)]
            else:
                probs = [answer["probabilities"][f"value_{j}"] for j in range(len(groups))]
                plans.append([(groups, log_prob(probs), 1.0)])
                winner = max(range(len(probs)), key=probs.__getitem__)
                chosen[index] = batch[index][1][2][groups[winner][0]]
        if extraction:
            predicted = self.extract_plans([r for _, r, _ in extraction],
                                           [v for _, _, v in extraction])
            for (index, _, legal), (nodes, winner) in zip(extraction, predicted, strict=True):
                for groups, lp in nodes:
                    partition = [[j for k in group for j in by_value[index][k]]
                                 for group in groups]
                    plans[index].append((partition, lp, 1.0 / len(nodes)))
                chosen[index] = legal[winner]
        return plans, chosen


def log_prob(values):
    p = torch.tensor(values, dtype=torch.float32, device="cuda").clamp_min(1e-8)
    return (p / p.sum()).log()


def probability_loss(scores, plans):
    """KL(teacher || student) after aggregating student mass within each legal branch."""
    indexes, branches, nodes, teacher, weights = [], [], [], [], []
    width = scores.size(1)
    for row, plan in enumerate(plans):
        for groups, logp, weight in plan:
            node = len(weights)
            weights.append(weight)
            teacher.append(logp)
            for group in groups:
                branch = len(nodes)
                nodes.append(node)
                indexes.extend(row*width+j for j in group)
                branches.extend([branch]*len(group))
    if not nodes:
        return scores[0, 0] * 0
    dev = scores.device
    branch_id = torch.tensor(branches, device=dev)
    node_id = torch.tensor(nodes, device=dev)
    logits = scores.flatten()[torch.tensor(indexes, device=dev)]
    maxima = logits.new_full((len(nodes),), -torch.inf).scatter_reduce_(
        0, branch_id, logits.detach(), reduce="amax",
    )
    branch_mass = logits.new_zeros(len(nodes)).scatter_add_(
        0, branch_id, (logits-maxima[branch_id]).exp(),
    ).log() + maxima
    maxima = logits.new_full((len(weights),), -torch.inf).scatter_reduce_(
        0, node_id, branch_mass.detach(), reduce="amax",
    )
    normalizers = logits.new_zeros(len(weights)).scatter_add_(
        0, node_id, (branch_mass-maxima[node_id]).exp(),
    ).log() + maxima
    student = branch_mass-normalizers[node_id]
    kl = F.kl_div(student, torch.cat(teacher), reduction="none", log_target=True)
    return (kl*logits.new_tensor(weights)[node_id]).sum()/len(plans)


def train_rows(files, excluded, seed):
    rng = random.Random(seed)
    readers = [pq.ParquetFile(file) for file in files]
    groups = [(i, j) for i, reader in enumerate(readers) for j in range(reader.num_row_groups)]
    while True:
        rng.shuffle(groups)
        for start in range(0, len(groups), 8):
            block = [readers[i].read_row_group(j, columns=COLUMNS).to_pylist()
                     for i, j in groups[start:start+8]]
            for rows in block:
                rng.shuffle(rows)
            for stripe in zip(*block):
                yield from (row for row in stripe if row["id"] not in excluded)
            shortest = min(map(len, block))
            for rows in block:
                yield from (row for row in rows[shortest:] if row["id"] not in excluded)


def make_batches(student, rows, context, size):
    batch = []
    for row in rows:
        example = encode_input(student, row, context)
        if example is not None:
            batch.append((row, example))
        if len(batch) == size:
            yield batch
            batch = []
    if batch:
        yield batch


def save(student, path):
    tmp = path.with_suffix(".part")
    save_file({k: v.detach().cpu() for k, v in student.named_parameters() if v.requires_grad}, tmp)
    tmp.replace(path)


@torch.no_grad()
def evaluate(student, cached):
    student.eval()
    totals, correct = Counter(), Counter()
    total_loss = 0.0
    for batch, plans, targets in cached:
        logits = student([example for _, example in batch])
        total_loss += float(probability_loss(logits, plans)) * len(batch)
        for scores, (row, example), target in zip(logits, batch, targets, strict=True):
            mass = defaultdict(float)
            for value, weight in zip(example[2], scores[:len(example[2])].softmax(0).tolist(), strict=True):
                mass[value] += weight
            kind = row["primitive"]
            totals[kind] += 1
            correct[kind] += max(mass, key=mass.get) == target
    count = sum(totals.values())
    return {"kl": total_loss/count, "teacher_agreement": sum(correct.values())/count,
            "by_primitive": {k: [correct[k], n] for k, n in totals.items()}}


def train(args):
    args.output.mkdir(parents=True)
    torch.manual_seed(args.seed)
    student = Student()
    student.heads.load_state_dict(load_file(args.heads))
    teachers = Teachers(args.extract, args.decider)
    manifest = json.loads((args.prepared/"manifest.json").read_text())
    if manifest["revision"] != REVISION:
        raise ValueError("Unexpected dataset revision")
    excluded = set(manifest["held_out_ids"]["validation"] + manifest["held_out_ids"]["test"])
    files = release(args.release) + [args.prepared/"recovered-pilot.parquet"]
    params = [p for p in student.parameters() if p.requires_grad]
    opt = torch.optim.AdamW([
        {"params": student.heads.parameters(), "lr": 1e-4},
        {"params": [p for p in student.backbone.parameters() if p.requires_grad], "lr": 5e-5},
    ])
    config = {**checkpoint_config(student, args.context), "dataset_revision": REVISION,
              "rank": 8, "targets": TARGETS, "head_init": str(args.heads),
              "batch_size": args.batch_size, "microbatch": args.microbatch,
              "teacher_revisions": {p.name: p.with_suffix(".revision").read_text().strip()
                                    for p in [args.extract, args.decider]},
              "hours": args.hours, "steps": args.steps, "labels_used": False}
    (args.output/"config.json").write_text(json.dumps(config, indent=2))
    valid = []
    seen = Counter()
    for row in records([args.prepared/"validation.parquet"], COLUMNS):
        kind = row["primitive"]
        if seen[kind] < args.validation_per_kind:
            valid.append(row)
            seen[kind] += 1
    cached = [(b, *teachers.targets(b)) for b in
              make_batches(student, valid, args.context, args.microbatch)]

    def report(**entry):
        with (args.output/"history.jsonl").open("a", encoding="utf-8") as stream:
            print(json.dumps(entry), file=stream)
        print(json.dumps(entry), flush=True)

    best = evaluate(student, cached)
    report(step=0, validation=best)
    save(student, args.output/"best.safetensors")
    start = time.monotonic()
    rows = train_rows(files, excluded, args.seed)
    batches = make_batches(student, rows, args.context, args.batch_size)
    seen = Counter()
    for step, batch in enumerate(islice(batches, args.steps), 1):
        student.train()
        opt.zero_grad(set_to_none=True)
        batch_loss = 0.0
        for i in range(0, len(batch), args.microbatch):
            micro = batch[i:i+args.microbatch]
            plans, _ = teachers.targets(micro)
            scores = student([example for _, example in micro])
            loss = probability_loss(scores, plans)*len(micro)/len(batch)
            loss.backward()
            batch_loss += float(loss.detach())
            seen.update(row["primitive"] for row, _ in micro)
        if step == 1 and not any(p.grad is not None and bool(p.grad.count_nonzero())
                                 for p in student.backbone.parameters() if p.requires_grad):
            raise RuntimeError("LoRA received no teacher signal")
        torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        opt.step()
        elapsed = time.monotonic()-start
        if step in {1, 2, 3, 5} or step % 10 == 0:
            report(step=step, elapsed_seconds=elapsed, kl=batch_loss, fields=dict(seen),
                   peak_cuda_bytes=torch.cuda.max_memory_allocated())
        done = step == args.steps or (args.hours is not None and elapsed >= args.hours*3600)
        if done or step % args.eval_every == 0:
            metrics = evaluate(student, cached)
            report(step=step, validation=metrics)
            save(student, args.output/"latest.safetensors")
            if metrics["kl"] < best["kl"]:
                best = metrics
                save(student, args.output/"best.safetensors")
        if done:
            report(done=True, updates=step, seconds=time.monotonic()-start,
                   best_validation=best)
            return


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("prepared", "release", "heads", "extract", "decider", "output"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    budget = parser.add_mutually_exclusive_group(required=True)
    budget.add_argument("--hours", type=float)
    budget.add_argument("--steps", type=int)
    parser.add_argument("--context", type=int, default=1024)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--microbatch", type=int, default=4)
    parser.add_argument("--seed", type=int, default=7319)
    parser.add_argument("--eval-every", type=int, default=125)
    parser.add_argument("--validation-per-kind", type=int, default=8)
    args = parser.parse_args()
    if min(args.context, args.microbatch, args.batch_size, args.eval_every,
           args.validation_per_kind, args.steps or args.hours or 0) <= 0:
        parser.error("Training budgets and batch sizes must be positive")
    train(args)

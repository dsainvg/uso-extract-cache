"""Single-pass grounded extraction and decisions on a frozen LFM2 backbone."""

import argparse
import json
import random
import re
import time
from bisect import bisect_left, bisect_right
from datetime import date, timedelta
from itertools import islice
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from transformers import AutoModel, AutoTokenizer

from .storage import rows, write_rows

BASE = "LiquidAI/LFM2-350M"
REVISION = "f37d3f5c8c5484bc01dad379a595cf4c68c4e70e"
KINDS = ("string", "number", "float", "date", "boolean", "enum")
PATTERNS = {
    "number": r"(?<![\w.,+-])[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?!\w|[.,-][0-9])",
    "float": r"(?<![\w.,+-])[+-]?(?:[0-9]{1,3}(?:,[0-9]{3})+|[0-9]+)(?:\.[0-9]+)?(?!\w|[.,-][0-9])",
    "date": r"(?<!\d)\d{4}-\d{2}-\d{2}(?!\d)",
}


def candidates(document, schema):
    kind = schema["type"]
    if kind == "string":
        words = list(re.finditer(r"\w+(?:['’-]\w+)*|[^\w\s]", document))
        seen = set()
        for i, word in enumerate(words):
            for end in words[i : i + 8]:
                span = (word.start(), end.end())
                if schema.get("line_spans"):
                    seen.add(span)
                yield *span, document[span[0] : span[1]]
        if schema.get("line_spans"):
            lines = list(
                re.finditer(
                    r"[^\s\n](?:[^\n]*?[^\s\n])?(?=[ \t]*$)", document, re.MULTILINE
                )
            )
            for i, line in enumerate(lines):
                for end in lines[i : i + 6]:
                    span = (line.start(), end.end())
                    if span not in seen:
                        yield *span, document[span[0] : span[1]]
    else:
        for match in re.finditer(PATTERNS[kind], document):
            raw = match[0]
            if kind == "date":
                try:
                    date.fromisoformat(raw)
                except ValueError:
                    continue
                value = raw
            elif kind == "number":
                value = int(raw.replace(",", ""))
            else:
                value = round(
                    float(raw.replace(",", "")) * schema.get("multiplier", 1),
                    schema.get("precision", 6),
                )
            yield match.start(), match.end(), value


def encode(tokenizer, row, limit, *, source_spans=None):
    doc, spec = row["document"], row["schema"]
    kind = spec["type"]
    if kind not in KINDS or "reference_unit" in spec:
        raise ValueError(f"Unsupported compact extraction schema: {spec}")
    prefix = row.get("_context", "")
    field = f"Field: {kind}. {spec.get('instructions', '')}\n"
    first = getattr(tokenizer, "uso_question_first", False)
    heading = prefix + (field if first else "") + "Document:\n"
    shift = len(heading)
    prompt = heading + doc + "\n" + ("" if first else field)
    if kind in ("boolean", "enum"):
        options = [True, False] if kind == "boolean" else spec["options"]
        if (
            not options
            or (
                kind == "enum"
                and not all(isinstance(v, str) and v.strip() for v in options)
            )
            or len(set(options)) != len(options)
        ):
            raise ValueError("Expected distinct decision options")
        spans = []
        # A label in the document can be stronger evidence than its prompt
        # embedding. Keep the declared option available for implicit decisions.
        for option in options:
            aliases = (
                [option]
                if kind == "enum"
                else (
                    ["yes", "true", "settled"] if option else ["no", "false", "unpaid"]
                )
            )
            for alias in aliases:
                for hit in re.finditer(
                    r"(?<!\w)" + re.escape(alias) + r"(?!\w)", doc, re.IGNORECASE
                ):
                    spans.append((shift + hit.start(), shift + hit.end(), option))
        for option in options:
            label = str(option).lower() if kind == "boolean" else option
            prompt += "Option: "
            spans.append((len(prompt), len(prompt) + len(label), option))
            prompt += label + "\n"
    prompt += "Answer:"
    tokens = tokenizer(prompt, return_offsets_mapping=True, add_special_tokens=False)
    ids = tokens["input_ids"]
    if len(ids) > limit:
        raise ValueError(f"Input exceeds {limit} tokens")
    if kind not in ("boolean", "enum"):
        evidence = candidates(doc, spec) if source_spans is None else source_spans
        spans = ((a + shift, b + shift, v) for a, b, v in evidence)
    starts, ends = zip(*tokens["offset_mapping"])
    # Index zero is a learned null candidate. Duplicate source values retain
    # separate evidence locations and share probability mass during training.
    locations = [(len(ids) - 1, len(ids) - 1)]
    values = [None]
    for a, b, value in spans:
        locations.append((bisect_right(ends, a), bisect_left(starts, b) - 1))
        values.append(value)
    return ids, locations, values, KINDS.index(kind)


class CompactModel(nn.Module):
    def __init__(self, device, width=96):
        super().__init__()
        self.tokenizer = AutoTokenizer.from_pretrained(BASE, revision=REVISION)
        self.backbone = AutoModel.from_pretrained(
            BASE,
            revision=REVISION,
            dtype=torch.float32 if device == "cpu" else torch.bfloat16,
        ).to(device)
        self.backbone.requires_grad_(False).eval()
        hidden = self.backbone.config.hidden_size
        self.heads = nn.ModuleDict(
            {
                "start": nn.Linear(hidden, width),
                "end": nn.Linear(hidden, width),
                "query": nn.Linear(hidden, width),
                "kind_embedding": nn.Embedding(len(KINDS), width),
                "null": nn.Linear(hidden, len(KINDS)),
            }
        ).to(device)

    @torch.no_grad()
    def token_features(self, examples):
        device = self.heads["start"].weight.device
        ids = [e[0] for e in examples]
        ids = nn.utils.rnn.pad_sequence(
            [torch.tensor(seq) for seq in ids],
            batch_first=True,
            padding_value=self.tokenizer.eos_token_id,
        ).to(device)
        last = torch.tensor([len(e[0]) - 1 for e in examples], device=device)
        mask = torch.arange(ids.size(1), device=device)[None, :] <= last[:, None]
        return self.backbone(
            input_ids=ids, attention_mask=mask, use_cache=False
        ).last_hidden_state

    def forward(self, examples, features=None):
        device = self.heads["start"].weight.device
        h = self.token_features(examples) if features is None else features.to(device)
        h = h.float()
        last = torch.tensor([len(e[0]) - 1 for e in examples], device=device)
        locations = [e[1] for e in examples]
        kinds = [e[3] for e in examples]
        batch = torch.arange(len(examples), device=device)
        context = h[batch, last]
        kind_ids = torch.tensor(kinds, device=device)
        query = (
            self.heads["query"](context) + self.heads["kind_embedding"](kind_ids)
        ).tanh()
        points = nn.utils.rnn.pad_sequence(
            [torch.tensor(x) for x in locations], batch_first=True, padding_value=-1
        ).to(device)
        # Project each token once even when many candidate spans overlap.
        start = self.heads["start"](h)[batch[:, None], points[..., 0]]
        end = self.heads["end"](h)[batch[:, None], points[..., 1]]
        scores = ((start + end).tanh() * query[:, None]).sum(-1) / query.size(-1) ** 0.5
        scores[:, 0] = self.heads["null"](context)[batch, kind_ids]
        return scores.masked_fill(points[..., 0] < 0, -torch.inf)


def synthetic(count, split, seed):
    rng = random.Random(f"{seed}/{split}")
    for i in range(count):
        kind = KINDS[i % len(KINDS)]
        name = rng.choice(
            ("Pens", "Blue clips", "Paper rolls", "Envelopes", "Ink", "Tape")
        )
        units = rng.randint(1, 99)
        price = rng.randint(1, 9900) / 100
        day = date(2024, 1, 1) + timedelta(days=rng.randrange(1200))
        paid = rng.choice((True, False))
        team = rng.choice(("sales", "support", "billing"))
        fields = [
            (rng.choice(("Product", "Item")), name),
            (rng.choice(("Quantity", "Units")), units),
            (rng.choice(("Price", "Unit cost")), f"{price:.2f}"),
            (rng.choice(("Issued", "Issue date")), day),
            ("Paid", "yes" if paid else "no"),
            ("Department", team),
            ("Order ID", rng.randint(100, 999)),
            ("Ship date", day + timedelta(days=3)),
        ]
        idx = i % len(KINDS)
        label = fields[idx][0]
        target = [name, units, price, day.isoformat(), paid, team][idx]
        if rng.random() < 0.1:
            fields.pop(idx)
            target = None
        rng.shuffle(fields)
        doc = rng.choice(("; ", "\n", " | ")).join(f"{k}: {v}" for k, v in fields)
        spec = {"type": kind, "instructions": f"Return the {label.lower()}."}
        if i // len(KINDS) % 2:
            clauses = [
                f"The product is {name}.",
                f"We ordered {units} units.",
                f"The price per unit is {price:.2f}.",
                f"The invoice was issued on {day}.",
                rng.choice(("Payment received: yes.", "The bill is settled."))
                if paid
                else rng.choice(("Payment received: no.", "The bill is unpaid.")),
                f"Contact the {team} department.",
                f"Reference number {rng.randint(100, 999)}.",
                f"Shipping is scheduled for {day + timedelta(days=3)}.",
            ]
            if target is None:
                clauses.pop(idx)
            rng.shuffle(clauses)
            doc = " ".join(clauses)
            spec["instructions"] = (
                "Name the product.",
                "Give the quantity ordered.",
                "What was the unit cost?",
                "Give the issue date.",
                "Was payment received?",
                "Return the responsible department.",
            )[idx]
        if kind == "enum":
            spec["options"] = rng.sample(["sales", "support", "billing"], 3)
        if i // len(KINDS) % 3 == 2:
            # Two fields of the same type force the query to identify its target.
            products = [
                rng.choice(("Copper", "Silver", "Green", "Cotton", "Red", "Steel"))
                + " "
                + rng.choice(("wire", "washers", "tape", "boxes", "clips", "labels"))
                for _ in range(2)
            ]
            choices = rng.sample(
                ["finance", "store", "returns", "shipping", "support", "sales"], 3
            )
            names, vals = {
                "string": (["Original item", "Replacement item"], products),
                "number": (
                    ["Ordered count", "Received count"],
                    [units, rng.randint(1, 120)],
                ),
                "float": (
                    ["Quoted rate", "Final rate"],
                    [price, rng.randint(1, 9900) / 100],
                ),
                "date": (
                    ["Request date", "Approval date"],
                    [
                        day.isoformat(),
                        (day + timedelta(days=rng.randint(1, 12))).isoformat(),
                    ],
                ),
                "boolean": (
                    ["Payment confirmed", "Shipment confirmed"],
                    [paid, rng.choice([True, False])],
                ),
                "enum": (["Sending team", "Receiving team"], rng.sample(choices, 2)),
            }[kind]
            field = rng.randrange(2)
            target = vals[field]
            entries = [("Ticket", str(rng.randrange(1000, 9000)))]
            for j, (key, val) in enumerate(zip(names, vals)):
                if j == field and rng.random() < 0.12:
                    target = None
                    continue
                if kind == "boolean":
                    val = "yes" if val else "no"
                entries.append((key, str(val)))
            rng.shuffle(entries)
            doc = "; ".join(f"{k}: {v}" for k, v in entries)
            spec["instructions"] = rng.choice(
                ("Find the {}.", "Return the {}.", "What is the {}?")
            ).format(names[field].lower())
            if kind == "enum":
                spec["options"] = rng.sample(choices, len(choices))
        yield {
            "source": "compact-invoices",
            "source_id": f"{split}-{seed}-{i}",
            "split": split,
            "document": doc,
            "schema": spec,
            "target": target,
        }


def row_evidence(row):
    document = row["document"]
    if "row_spans" not in row:
        yield from (line for line in document.splitlines() if line.strip())
        return
    previous_end = 0
    for start, end in row["row_spans"]:
        if not (
            type(start) is int
            and type(end) is int
            and previous_end <= start < end <= len(document)
        ):
            raise ValueError(
                "Expected ordered, nonoverlapping row_spans in document coordinates"
            )
        yield document[start:end]
        previous_end = end


def selected_values(fields):
    return {k: v["value"] if isinstance(v, dict) else v for k, v in fields.items()}


def slots(row):
    """Yield one ready scalar at a time and accept its resolved prediction."""
    schema = row["schema"]
    if schema["type"] not in ("object", "list"):
        return (yield row, ())
    listed = schema["type"] == "list"
    item = schema["items"] if listed else schema
    if item["type"] != "object" or any(
        child["type"] not in KINDS for child in item["fields"].values()
    ):
        raise ValueError(
            "Compact composites support objects of scalar fields and lists of those objects"
        )
    result = []
    for index, evidence in enumerate(
        row_evidence(row) if listed else [row["document"]]
    ):
        fields = {}
        for name, child in item["fields"].items():
            instruction = child.get("instructions", f"Return the {name}.")
            context = {}
            if result:
                context["previous_row"] = selected_values(result[-1])
            if fields:
                context["current_fields"] = selected_values(fields)
            request = {
                "document": evidence,
                "schema": {**child, "instructions": instruction},
            }
            if context:
                request["_context"] = (
                    "Prior results: "
                    + json.dumps(context, ensure_ascii=False, separators=(",", ":"))
                    + "\n"
                )
            path = (index, name) if listed else (name,)
            prediction = yield request, path
            fields[name] = prediction["value"]
        result.append(fields)
    return {"value": result if listed else result[0]}


def supervised_slots(records):
    for row in records:
        target = row["target"]
        if row["schema"]["type"] == "list" and len(target) != sum(
            1 for _ in row_evidence(row)
        ):
            raise ValueError("Expected one target object per evidence row")
        protocol = slots(row)
        pending = next(protocol, None)
        while pending is not None:
            request, path = pending
            value = target
            for key in path:
                value = value[key]
            yield {**request, "target": value}
            try:
                pending = protocol.send({"value": value})
            except StopIteration:
                break


def prepare_batches(model, records, limit, cache, batch_size=16):
    records = list(supervised_slots(records))
    examples = [encode(model.tokenizer, r, limit) for r in records]
    features = [None] * len(records)
    if cache:
        for i in range(0, len(records), batch_size):
            batch = examples[i : i + batch_size]
            hidden = model.token_features(batch).cpu()
            for j, e in enumerate(batch):
                features[i + j] = hidden[j, : len(e[0])].clone()
    data = []
    for e, r, h in zip(examples, records, features, strict=True):
        matching = [v == r["target"] for v in e[2]]
        if not any(matching):
            raise ValueError(f"Target outside compact candidates: {r['target']!r}")
        data.append((e, matching, h))
    return data


def batch_loss(model, batch):
    examples, matching, features = zip(*batch)
    hidden = (
        None
        if features[0] is None
        else nn.utils.rnn.pad_sequence(features, batch_first=True)
    )
    scores = model(examples, hidden)
    mask = nn.utils.rnn.pad_sequence(
        [torch.tensor(x) for x in matching], batch_first=True
    ).to(scores.device)
    nll = scores.logsumexp(-1) - scores.masked_fill(~mask, -torch.inf).logsumexp(-1)
    return scores, nll


def probabilities(values, probs):
    mass = {}
    for v, p in zip(values, probs):
        mass[v] = mass.get(v, 0.0) + p
    return mass


@torch.inference_mode()
def validate_epoch(model, data, batch_size=16):
    total_loss = 0.0
    hits, counts = {}, {}
    for i in range(0, len(data), batch_size):
        batch = data[i : i + batch_size]
        scores, nll = batch_loss(model, batch)
        total_loss += nll.sum().item()
        for (e, matching, _), p in zip(batch, scores.softmax(-1).tolist()):
            mass = probabilities(e[2], p)
            kind = KINDS[e[3]]
            correct = max(mass, key=mass.get) == e[2][matching.index(True)]
            hits[kind] = hits.get(kind, 0) + correct
            counts[kind] = counts.get(kind, 0) + 1
    return {
        "val_loss": total_loss / len(data),
        "val_accuracy": sum(hits.values()) / len(data),
        "accuracy_by_type": {k: hits[k] / n for k, n in counts.items()},
    }


def checkpoint_config(model, limit):
    return {
        "base": BASE,
        "revision": REVISION,
        "types": KINDS,
        "context": limit,
        "backbone_parameters": sum(p.numel() for p in model.backbone.parameters()),
        "head_parameters": sum(p.numel() for p in model.heads.parameters()),
    }


def fit(model, train, validation, args, limit):
    rng = random.Random(17)
    optimizer = torch.optim.AdamW(model.heads.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, factor=0.5, patience=2, threshold=0.001, threshold_mode="abs"
    )
    folder = Path(args.checkpoint)
    folder.mkdir(parents=True, exist_ok=False)
    (folder / "config.json").write_text(
        json.dumps(checkpoint_config(model, limit), indent=2)
    )
    start = time.perf_counter()
    has_validation = bool(validation)
    train = prepare_batches(model, train, limit, args.cache_features, args.batch_size)
    validation = prepare_batches(
        model, validation, limit, args.cache_features, args.batch_size
    )
    if not train or (has_validation and not validation):
        raise ValueError(
            "Each supplied partition needs at least one scalar training or validation field"
        )
    best = progress = float("inf")
    best_epoch = stale = 0
    reason = "epoch limit"
    if args.max_hours and time.perf_counter() - start >= args.max_hours * 3600:
        raise TimeoutError("Time budget elapsed during data preparation")
    for epoch in range(1, args.epochs + 1):
        rng.shuffle(train)
        total_loss = 0.0
        for i in range(0, len(train), args.batch_size):
            batch = train[i : i + args.batch_size]
            _, nll = batch_loss(model, batch)
            loss = nll.mean()
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(
                model.heads.parameters(), 1, error_if_nonfinite=True
            )
            optimizer.step()
            total_loss += nll.detach().sum().item()
            if args.max_hours and time.perf_counter() - start >= args.max_hours * 3600:
                reason = "time budget"
                break
        metrics = {
            "epoch": epoch,
            "train_loss": total_loss / (i + len(batch)),
            "lr": optimizer.param_groups[0]["lr"],
        }
        if validation:
            metrics.update(validate_epoch(model, validation, args.batch_size))
            score = metrics["val_loss"]
            scheduler.step(score)
            if score < progress - 0.001:
                progress = score
                stale = 0
            else:
                stale += 1
        else:
            score = -epoch
        if score < best:
            best = score
            best_epoch = epoch
            tmp = folder / "heads.tmp"
            save_file(
                {k: v.cpu() for k, v in model.heads.state_dict().items()}, str(tmp)
            )
            tmp.replace(folder / "heads.safetensors")
        metrics.update(best_epoch=best_epoch, seconds=time.perf_counter() - start)
        with (folder / "history.jsonl").open("a", encoding="utf8") as f:
            print(json.dumps(metrics), file=f)
        print(json.dumps(metrics), flush=True)
        if reason == "time budget":
            break
        if validation and stale >= args.patience:
            reason = "validation plateau"
            break
    return {
        "epochs": epoch,
        "best_epoch": best_epoch,
        "stop_reason": reason,
        "train_seconds": time.perf_counter() - start,
    }


def decode(row, e, probs):
    mass = probabilities(e[2], probs)
    best = max(mass, key=mass.get)
    if best is not None and row["schema"]["type"] in ("boolean", "enum"):
        options = (
            [True, False]
            if row["schema"]["type"] == "boolean"
            else row["schema"]["options"]
        )
        best = {
            "value": best,
            "options": options,
            "probabilities": [mass[x] / sum(probs[1:]) for x in options],
        }
    return {"value": best, "p_null": probs[0]}


def batch_predictions(model, requests, limit, batch_size=16):
    """Batch independent documents while preserving each document's slot order."""
    if batch_size < 1:
        raise ValueError("batch_size must be positive")
    requests = iter(requests)
    while group := list(islice(requests, batch_size)):
        protocols = [slots(row) for row in group]
        answers = [None] * len(group)
        ready = {}
        for i, protocol in enumerate(protocols):
            try:
                ready[i], _ = next(protocol)
            except StopIteration as done:
                answers[i] = done.value
        while ready:
            examples = [encode(model.tokenizer, row, limit) for row in ready.values()]
            with torch.inference_mode():
                probs = model(examples).softmax(-1).tolist()
            next_ready = {}
            for (i, row), example, weights in zip(
                ready.items(), examples, probs, strict=True
            ):
                prediction = decode(row, example, weights[: len(example[2])])
                try:
                    next_ready[i], _ = protocols[i].send(prediction)
                except StopIteration as done:
                    answers[i] = done.value
            ready = next_ready
        yield from answers


def predict(model, row, limit):
    return next(batch_predictions(model, [row], limit, 1))


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("output")
    prep.add_argument("--count", type=int, default=2304)
    prep.add_argument(
        "--split", choices=["train", "validation", "test"], default="train"
    )
    for name in ("train", "predict"):
        cmd = sub.add_parser(name)
        cmd.add_argument("input")
        cmd.add_argument("checkpoint")
        cmd.add_argument("--device", default="cuda")
        if name == "train":
            cmd.add_argument("--epochs", type=int, default=4)
            cmd.add_argument("--validation")
            cmd.add_argument("--patience", type=int, default=6)
            cmd.add_argument("--max-hours", type=float)
            cmd.add_argument("--cache-features", action="store_true")
        else:
            cmd.add_argument("output")
        cmd.add_argument("--batch-size", type=int, default=16)
    args = parser.parse_args()
    if args.command == "prepare":
        write_rows(args.output, synthetic(args.count, args.split, 17))
        return

    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    torch.manual_seed(17)
    model = CompactModel(args.device)
    limit = 512
    if args.command == "train":
        records = list(rows(args.input))
        if (
            not records
            or any(r["split"] != "train" for r in records)
            or args.epochs < 1
        ):
            raise ValueError("Expected training rows and positive epochs")
        validation = list(rows(args.validation)) if args.validation else []
        if args.validation and (
            not validation or any(r["split"] != "validation" for r in validation)
        ):
            raise ValueError("Expected held-out validation rows")
        if args.patience < 1 or (args.max_hours is not None and args.max_hours <= 0):
            raise ValueError("Expected positive patience and compute budget")
        result = fit(model, records, validation, args, limit)
        config = {**checkpoint_config(model, limit), **result}
        folder = Path(args.checkpoint)
        temp = folder / "config.tmp"
        temp.write_text(json.dumps(config, indent=2))
        temp.replace(folder / "config.json")
        print(json.dumps(config), flush=True)
    else:
        folder = Path(args.checkpoint)
        config = json.loads((folder / "config.json").read_text())
        if (config["base"], config["revision"]) != (BASE, REVISION):
            raise ValueError("Incompatible compact backbone")
        model.tokenizer.uso_question_first = config.get("question_first", False)
        model.heads.load_state_dict(load_file(str(folder / "heads.safetensors")))

        def predictions():
            source = iter(rows(args.input))
            while group := list(islice(source, args.batch_size)):
                start = time.perf_counter()
                outputs = list(
                    batch_predictions(model, group, config["context"], args.batch_size)
                )
                elapsed = time.perf_counter() - start
                for r, output in zip(group, outputs, strict=True):
                    yield {
                        **{k: r.get(k) for k in ("source", "source_id")},
                        **output,
                        "seconds": elapsed,
                    }

        write_rows(args.output, predictions())


if __name__ == "__main__":
    main()

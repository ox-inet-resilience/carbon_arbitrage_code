"""
Edit the text of a Word document as tracked changes, so that the authors can
accept or reject each edit in Word.

    python docx_tracked_edits.py dump IN.docx
        Print the text of every paragraph and table, with the place of each image
        (<<media/imageN.png>>) and the deleted text of existing tracked changes.
    python docx_tracked_edits.py apply IN.docx EDITS.json OUT.docx [--author NAME]
        Apply the edits and then verify OUT.docx as below.
    python docx_tracked_edits.py verify IN.docx OUT.docx [--author NAME]
        Check that rejecting the changes of the author in OUT.docx gives back the
        text of IN.docx, and print a word diff of accepting them.

EDITS.json is a list of {"context": ..., "old": ..., "new": ...}. "context" must
occur in exactly one paragraph of the document, once, and contain "old" exactly
once. An optional "anchor" is another text of the same paragraph (or of the same
table cell), for a context that is not unique by itself. Text that is in an
equation is matched by {"equation": true, "old": ..., "new": ...}, where "old" is
the whole text of one run of the equation.

EDITS.json quotes the manuscript: do not commit it, this repository is public.
"""

import argparse
import copy
import datetime
import difflib
import json
import re
import zipfile

from lxml import etree

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"
DOCUMENT = "word/document.xml"


def read_root(path):
    with zipfile.ZipFile(path) as z:
        return etree.fromstring(z.read(DOCUMENT))


class Editor:
    def __init__(self, root, author):
        self.root = root
        self.author = author
        self.date = datetime.datetime.now(datetime.timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%SZ"
        )
        ids = [e.get(W + "id") for e in root.iter() if isinstance(e.tag, str)]
        self.last_id = 1000 + max(
            (int(v) for v in ids if v and v.lstrip("-").isdigit()), default=0
        )

    def make_mark(self, tag):
        self.last_id += 1
        mark = etree.Element(W + tag)
        mark.set(W + "id", str(self.last_id))
        mark.set(W + "author", self.author)
        mark.set(W + "date", self.date)
        return mark

    def replace(self, p, context, old, new):
        ts, s = get_visible_text(p)
        start = s.index(context) + context.index(old)
        end = start + len(old)
        # Delete and insert only what differs, but keep numbers whole.
        while new and start < end and s[start] == new[0] and not new[0].isdigit():
            start, new = start + 1, new[1:]
        while new and start < end and s[end - 1] == new[-1] and not new[-1].isdigit():
            end, new = end - 1, new[:-1]

        position = 0
        runs = []
        anchor = None  # The element after which the new text goes
        for t in ts:
            length = len(t.text or "")
            if start == end and position < start <= position + length:
                anchor = isolate(t, 0, start - position)
                break
            a = max(start, position) - position
            b = min(end, position + length) - position
            if a < b:
                runs.append(isolate(t, a, b))
            position += length
        for run in runs:
            deletion = self.make_mark("del")
            run.getparent().replace(run, deletion)
            deletion.append(run)
            for t in run.findall(W + "t"):
                t.tag = W + "delText"
            anchor = deletion
        assert anchor is not None, f"nothing to edit at {context!r}"
        if new:
            self.insert_after(anchor, make_run(runs[-1] if runs else anchor, new))

    def insert_after(self, anchor, run):
        insertion = self.make_mark("ins")
        insertion.append(run)
        parent = anchor.getparent()
        if parent.tag != W + "ins":
            anchor.addnext(insertion)
            return
        # Insertions cannot be nested: split the existing one at the anchor.
        tail = list(parent)[parent.index(anchor) + 1 :]
        parent.addnext(insertion)
        if tail:
            rest = etree.Element(W + "ins", dict(parent.attrib))
            self.last_id += 1
            rest.set(W + "id", str(self.last_id))
            rest.extend(tail)
            insertion.addnext(rest)

    def replace_in_equation(self, old, new):
        found = [t for t in self.root.iter(M + "t") if t.text == old]
        assert len(found) == 1, f"{old!r} is in {len(found)} equation runs"
        run = found[0].getparent()
        new_run = copy.deepcopy(run)
        new_run.find(M + "t").text = new
        deletion, insertion = self.make_mark("del"), self.make_mark("ins")
        run.getparent().replace(run, deletion)
        deletion.append(run)
        insertion.append(new_run)
        deletion.addnext(insertion)


def get_visible_text(p):
    """The text elements of a paragraph that are not deleted, and their text."""
    ts = [
        t
        for t in p.iter(W + "t")
        if t.getparent().tag == W + "r"
        and not any(a.tag == W + "del" for a in t.iterancestors())
    ]
    return ts, "".join(t.text or "" for t in ts)


def make_run(like, text):
    run = etree.Element(W + "r")
    properties = like.find(W + "rPr")
    if properties is not None:
        run.append(copy.deepcopy(properties))
    t = etree.SubElement(run, W + "t")
    t.text = text
    t.set(XML_SPACE, "preserve")
    return run


def isolate(t, a, b):
    """Split the run of t so that t.text[a:b] is alone in a run; return that."""
    run = t.getparent()
    allowed = {W + "rPr", W + "t", W + "lastRenderedPageBreak"}
    assert {c.tag for c in run} <= allowed and len(run.findall(W + "t")) == 1, (
        f"the run of {t.text!r} has more than text"
    )
    parts = [t.text[:a], t.text[a:b], t.text[b:]]
    new_runs = [make_run(run, part) if part else None for part in parts]
    for new_run in new_runs:
        if new_run is not None:
            run.addprevious(new_run)
    run.getparent().remove(run)
    return new_runs[1]


def find_paragraph(root, context, anchor):
    def matches(p):
        text = get_visible_text(p)[1]
        if context not in text:
            return False
        if anchor is None or anchor in text:
            return True
        cells = [a for a in p.iterancestors() if a.tag == W + "tc"]
        return any(
            anchor in "".join(t.text or "" for t in cell.iter(W + "t"))
            for cell in cells
        )

    found = [p for p in root.iter(W + "p") if matches(p)]
    assert len(found) == 1, f"{context!r} is in {len(found)} paragraphs"
    n = get_visible_text(found[0])[1].count(context)
    assert n == 1, f"{context!r} occurs {n} times in its paragraph"
    return found[0]


def apply(in_path, edits_path, out_path, author):
    with open(edits_path) as f:
        edits = json.load(f)
    root = read_root(in_path)
    editor = Editor(root, author)
    for edit in edits:
        if edit.get("equation"):
            editor.replace_in_equation(edit["old"], edit["new"])
            continue
        context, old = edit["context"], edit["old"]
        assert context.count(old) == 1, f"{old!r} is not once in {context!r}"
        p = find_paragraph(root, context, edit.get("anchor"))
        editor.replace(p, context, old, edit["new"])
    xml = etree.tostring(root, xml_declaration=True, encoding="UTF-8", standalone=True)
    with zipfile.ZipFile(in_path) as zin, zipfile.ZipFile(out_path, "w") as zout:
        for info in zin.infolist():
            data = xml if info.filename == DOCUMENT else zin.read(info.filename)
            zout.writestr(info, data, compress_type=info.compress_type)
    print(f"Applied {len(edits)} edits; wrote {out_path}")


def get_paragraphs(root, author, accept):
    """The text of each paragraph once the changes of author are accepted, or
    rejected. The changes of the others stay as they are."""
    dropped = W + ("del" if accept else "ins")
    out = []
    for p in root.iter(W + "p"):
        out.append(
            "".join(
                t.text or ""
                for t in p.iter(W + "t", W + "delText", M + "t")
                if not any(
                    a.tag == dropped and a.get(W + "author") == author
                    for a in t.iterancestors()
                )
            )
        )
    return out


def verify(in_path, out_path, author):
    original, edited = read_root(in_path), read_root(out_path)
    # Reject rather than keep the changes the author may already have in the input
    before = get_paragraphs(original, author, accept=False)
    assert before == get_paragraphs(edited, author, accept=False), (
        "rejecting the changes does not give back the original text"
    )
    marks = list(edited.iter(W + "ins", W + "del"))
    ids = [m.get(W + "id") for m in marks]
    assert len(ids) == len(set(ids)), "duplicate ids of tracked changes"
    for m in marks:
        nested = m.tag == W + "ins" and any(a.tag == m.tag for a in m.iterancestors())
        assert not nested, "nested insertion"
    with zipfile.ZipFile(in_path) as a, zipfile.ZipFile(out_path) as b:
        assert a.namelist() == b.namelist() and b.testzip() is None
        changed = [n for n in a.namelist() if a.read(n) != b.read(n)]
    print("Rejecting the changes gives back the original text. Parts changed:", changed)

    before = get_paragraphs(original, author, accept=True)
    for x, y in zip(before, get_paragraphs(edited, author, accept=True)):
        if x == y:
            continue
        print("-----")
        x, y = x.split(" "), y.split(" ")
        matcher = difflib.SequenceMatcher(None, x, y, autojunk=False)
        for op, i, j, k, l in matcher.get_opcodes():
            if op != "equal":
                print(
                    "  ...", *x[max(0, i - 4) : i],
                    "[-" + " ".join(x[i:j]) + "-]",
                    "[+" + " ".join(y[k:l]) + "+]",
                    *x[j : j + 3],
                )  # fmt: skip


def dump(path):
    with zipfile.ZipFile(path) as z:
        rels = etree.fromstring(z.read("word/_rels/document.xml.rels"))
    targets = {r.get("Id"): r.get("Target") for r in rels}

    def get_text(element):
        out = ""
        for e in element.iter():
            if e.tag in (W + "t", M + "t"):
                out += e.text or ""
            elif e.tag == W + "delText":
                out += f"[DEL:{e.text or ''}]"
            elif isinstance(e.tag, str) and e.tag.endswith("}blip"):
                out += "".join(
                    f"<<{targets.get(v, v)}>>"
                    for k, v in e.attrib.items()
                    if k.endswith("}embed")
                )
        return out

    for i, block in enumerate(read_root(path)[0]):
        if block.tag == W + "tbl":
            print(i, "TABLE")
            for row in block.iter(W + "tr"):
                cells = [re.sub(r"\s+", " ", get_text(c)) for c in row.iter(W + "tc")]
                print("   |", " | ".join(cells))
        elif text := get_text(block).strip():
            print(i, text)


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    for name, files in [
        ("dump", ["docx"]),
        ("apply", ["docx", "edits", "output"]),
        ("verify", ["docx", "output"]),
    ]:
        command = commands.add_parser(name)
        for file in files:
            command.add_argument(file)
        if name != "dump":
            command.add_argument("--author", default="Claude")
    args = parser.parse_args()
    if args.command == "dump":
        dump(args.docx)
        return
    if args.command == "apply":
        apply(args.docx, args.edits, args.output, args.author)
    verify(args.docx, args.output, args.author)


if __name__ == "__main__":
    main()

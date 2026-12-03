"""Generate the B.Tech report-format chapters (report_chapters/*.tex) from sections/*.tex.

    python build_report.py && pdflatex report.tex && pdflatex report.tex

The conference paper (main.tex) and the report (report.tex) share sections/ as their single source.
report_chapters/14_future.tex is written by hand and is not regenerated.
"""
import os
import re

SRC, OUT = "sections", "report_chapters"
CHAPTER_LABELS = {"sec:intro", "sec:related", "sec:design", "sec:repro", "sec:pcm", "sec:gap", "sec:crr",
                  "sec:errors", "sec:curve", "sec:xmatch", "sec:discussion", "sec:conclusion", "sec:method"}


def wrap_tikz(s):
    s = re.sub(r"(\\begin\{tikzpicture\}.*?\\end\{tikzpicture\})",
               lambda m: ("\\figbox{1.0}{" if "Shared encoder" in m.group(1) else "\\figbox{0.85}{") + m.group(1) + "}",
               s, flags=re.S)
    return s.replace("\\input{parts/curve_fig.tex}", "\\figbox{0.85}{\\input{parts/curve_fig.tex}}")


def floats(s):
    s = s.replace("\\resizebox{\\columnwidth}{!}{", "\\fitbox{")
    s = re.sub(r"\\begin\{(table|figure)\*?\}\[t\]", r"\\begin{\1}[htbp]", s)
    s = s.replace("\\end{figure*}", "\\end{figure}").replace("\\end{table*}", "\\end{table}")

    def tab(m):
        t = m.group(0)
        t = t.replace("\\scriptsize\n", "\\small\n").replace("\\footnotesize\n", "\\small\n")
        t = re.sub(r"\\setlength\{\\tabcolsep\}\{[^}]*\}\n", "\\\\setlength{\\\\tabcolsep}{5pt}\n", t)
        return t
    s = re.sub(r"\\begin\{table\}.*?\\end\{table\}", tab, s, flags=re.S)
    return wrap_tikz(s)


SHORT = {
    "tab:gaps": "What the printed PMCR method leaves open",
    "tab:map": "Experiments grouped by aim",
    "tab:repro": "Reproduction of PMCR in Implementation A",
    "tab:pcm": "PCM against sham targets in the controlled study",
    "tab:xp": "Frozen cross-patient matching with the baseline encoder",
    "tab:aux": "Auxiliary losses in Implementation B",
    "tab:norm": "Intensity and feature standardisation at inference",
    "tab:fp01": "Inference readouts of the refinement",
    "tab:crr": "Refinement variants and inference readouts",
    "tab:folds": "Per-fold unseen-organ differences",
    "tab:b13": "False positives with and without target-absent training",
    "tab:curve": "Arms off the baseline's recall--precision curve",
    "tab:xfold": "Per-fold baseline recall and matching-loss change",
    "tab:xp2": "Filtering of appearance-only right-kidney matches",
    "tab:xmatch": "Cross-patient matching per fold",
    "fig:main": "Main comparisons from the controlled study",
    "fig:method": "The two components of PMCR",
    "fig:pcm": "What PCM pairs on one right-kidney episode",
    "fig:masks": "Right-kidney predictions for two median patients",
    "fig:b13": "False positives on slices without the organ",
    "fig:curve": "Ablation arms against the baseline's recall--precision curve",
}
WORDING = [
    ("This section analyses PCM", "This chapter analyses PCM"),
    ("auxiliary losses in this section", "auxiliary losses in this chapter"),
    ("This section reads every arm", "This chapter reads every arm"),
    ("Aim & Experiment & Section \\\\", "Aim & Experiment & Chapter \\\\"),
]


def captions(s):
    for lab, short in SHORT.items():
        i = s.find("\\label{" + lab + "}")
        if i < 0:
            continue
        j = s.rfind("\\caption{", 0, i)
        assert j >= 0, lab
        s = s[:j] + "\\caption[" + short + "]{" + s[j + len("\\caption{"):]
    # the widest table goes on a landscape page
    i = s.find("\\label{tab:xmatch}")
    if i >= 0:
        a = s.rfind("\\begin{table}", 0, i)
        b = s.find("\\end{table}", i)
        s = s[:a] + "\\begin{sidewaystable}" + s[a + len("\\begin{table}[htbp]"):b] + "\\end{sidewaystable}" + s[b + len("\\end{table}"):]
    for a, b in WORDING:
        s = s.replace(a, b)
    return s


def refs(s):
    s = s.replace("Sections~\\ref{sec:pcm} and~\\ref{sec:gap-transport}",
                  "Chapter~\\ref{sec:pcm} and Section~\\ref{sec:gap-transport}")

    def one(m):
        return ("Chapter" if m.group(1) in CHAPTER_LABELS else "Section") + "~\\ref{" + m.group(1) + "}"
    s = re.sub(r"Section~\\ref\{([^}]*)\}", one, s)
    s = re.sub(r"Sections~(\\ref\{sec:(?:pcm|gap|crr|errors|curve|xmatch)\})", r"Chapters~\1", s)
    return captions(s)


SMALL = {"a", "an", "the", "and", "of", "in", "on", "at", "to", "for", "with", "its"}


def tc(t):
    w = t.split()
    def cap(x):
        return "-".join(p[0].upper() + p[1:] if p else p for p in x.split("-"))
    return " ".join(x if (i and x.lower() in SMALL) or x.isupper() else cap(x) for i, x in enumerate(w))


def demote(s):
    s = s.replace("\\subsection{", "\\section{")
    return s


def body(name, title=None, label=None, runin_to=None):
    s = open(f"{SRC}/{name}.tex").read()
    if title is not None:
        s = re.sub(r"\\section\{[^\n]*\}\n\\label\{[^}]*\}\n", "", s, count=1)
    s = demote(s)
    if runin_to:
        s = re.sub(r"^\\emph\{([A-Z][^}]*)\.\} ", lambda m: f"\\{runin_to}{{{tc(m.group(1))}}}\n", s,
                   flags=re.M)
    s = re.sub(r"^\\emph\{([A-Z][^}]*)\.\} ", lambda m: f"\\paragraph{{{m.group(1)}}} ", s, flags=re.M)
    s = refs(floats(s))
    head = f"\\chapter{{{title}}}\n\\label{{{label}}}\n\n" if title else ""
    return head + s


def write(fn, s):
    open(f"{OUT}/{fn}.tex", "w").write(s)


def main():
    os.makedirs(OUT, exist_ok=True)
    intro = body("intro", "Introduction", "sec:intro")
    intro = intro.replace("The paper answers three questions in order.", "This report answers three questions in order.")
    write("01_intro", intro)

    bg = open(f"{SRC}/background.tex").read()
    a, b = bg.split("\\section{Problem Setup and Protocols}\n\\label{sec:problem}\n")
    a = a.replace("\\section{Related Work}\n\\label{sec:related}\n", "")
    a = re.sub(r"^\\emph\{([A-Z][^}]*)\.\} ", lambda m: f"\\section{{{tc(m.group(1))}}}\n", a, flags=re.M)
    write("02_related", "\\chapter{Related Work}\n\\label{sec:related}\n\n" + refs(a))

    g = open(f"{SRC}/gaps.tex").read()
    g = g.replace("\\section{The PMCR Method and Its Specification}\n\\label{sec:pmcr}\n", "")
    g = re.sub(r"^\\emph\{([A-Z][^}]*)\.\} ", lambda m: f"\\subsection{{{tc(m.group(1))}}}\n", g, flags=re.M)
    g = refs(floats(g))
    write("03_method", "\\chapter{Problem Setup and the PMCR Method}\n\\label{sec:method}\n\n"
          "\\section{Problem Setup and Protocols}\n\\label{sec:problem}\n" + refs(b)
          + "\n\\section{The PMCR Method and Its Specification}\n\\label{sec:pmcr}\n" + g)

    d = body("design", "Study Design", "sec:design", runin_to="section")
    write("04_design", d)
    write("05_repro", body("repro", "Reproduction of PMCR", "sec:repro"))
    write("06_pcm", body("pcm", "Analysis of Prototype Correlation Matching", "sec:pcm"))
    write("07_gap", body("gap", "Cross-Patient Gap and Auxiliary Losses", "sec:gap"))
    write("08_crr", body("crr", "Analysis of Class-Relation Reasoning", "sec:crr"))
    write("09_errors", body("errors", "False Positives and Target-Absent Slices", "sec:errors"))
    write("10_curve", body("curve", "Recall--Precision Analysis", "sec:curve"))
    write("11_xmatch", body("xmatch", "Cross-Patient Contrastive Matching", "sec:xmatch"))

    ds = open(f"{SRC}/discussion.tex").read()
    ds = ds.replace("\\section{Discussion}\n\\label{sec:discussion}\n", "")
    disc, rest = ds.split("\\emph{Limitations.} ")
    lim, concl = rest.split("\\section{Conclusion}\n\\label{sec:conclusion}\n")
    write("12_discussion", "\\chapter{Discussion}\n\\label{sec:discussion}\n" + refs(disc))
    write("13_conclusion", "\\chapter{Summary and Conclusions}\n\\label{sec:conclusion}\n\n" + refs(concl)
          + "\n\\section{Limitations}\n" + refs(lim))

    ab = open(f"{SRC}/abstract.tex").read()
    ab = ab.split("\\begin{abstract}\n")[1].split("\\end{abstract}")[0]
    write("00_abstract", ab)

    # references in order of first citation (IEEE)
    order = []
    files = ["00_abstract", "01_intro", "02_related", "03_method", "04_design", "05_repro", "06_pcm", "07_gap",
             "08_crr", "09_errors", "10_curve", "11_xmatch", "12_discussion", "13_conclusion", "14_future"]
    for fn in files:
        p = f"{OUT}/{fn}.tex"
        if not os.path.exists(p):
            continue
        for m in re.finditer(r"\\cite\{([^}]*)\}", open(p).read()):
            for k in m.group(1).split(","):
                if k.strip() not in order:
                    order.append(k.strip())
    r = open(f"{SRC}/refs.tex").read()
    items = re.split(r"(?=\\bibitem\{)", r.split("\\begin{thebibliography}{99}")[1].split("\\end{thebibliography}")[0])
    items = {re.match(r"\\bibitem\{([^}]*)\}", i).group(1): i.strip() for i in items if i.strip()}
    missing = [k for k in order if k not in items]
    assert not missing, missing
    keys = order + [k for k in items if k not in order]
    write("99_refs", "\\begin{thebibliography}{99}\n\\addcontentsline{toc}{chapter}{References}\n\n"
          + "\n\n".join(items[k] for k in keys) + "\n\n\\end{thebibliography}\n")
    print("cited", len(order), "of", len(items), "uncited:", [k for k in items if k not in order])


if __name__ == "__main__":
    main()

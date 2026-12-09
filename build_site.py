#!/usr/bin/env python3
"""Build docs/index.html from results/results.json.

    python build_site.py [--repo-url https://github.com/<user>/<repo>]

Every number on the page is read from results.json. Before writing, the script
checks that the sentences below are still TRUE for the numbers it was given, and
stops with a clear message if they are not (for example, after re-running on
updated data). That way the prose cannot silently drift away from the results.
"""
from __future__ import annotations

import argparse
import html
import json
import math
import re
import shutil
import struct
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent


GITHUB_URL = re.compile(r"^https://github\.com/[\w.-]+/[\w.-]+/?$")


def validate_repo_url(url: str) -> str:
    """Accept only a plain https://github.com/<user>/<repo> link (or nothing)."""
    if not url:
        return ""
    if not GITHUB_URL.match(url):
        raise ValueError(f"--repo-url must look like https://github.com/<user>/<repo> (got {url!r})")
    return url


def count_tests() -> int:
    """Number of test methods in tests/ (counted from source so no test code is imported)."""
    total = 0
    for f in sorted((ROOT / "tests").glob("test_*.py")):
        total += len(re.findall(r"^\s+def (test_\w+)\(", f.read_text(), flags=re.M))
    return total


def pct(v, d=1):
    return f"{100 * v:.{d}f}%"


def pts(v, d=1):
    return f"{100 * v:+.{d}f}"


def ci_pts(c):
    return f"[{pts(c['lo'])}, {pts(c['hi'])}]"


def ci_raw(c):
    return f"[{c['lo']:+.3f}, {c['hi']:+.3f}]"


def num(v):
    return f"{v:,}"


def check_claims(r, tm):
    """Verify every qualitative claim the page makes. Exit if any is false."""
    c = r["comparisons"]
    problems = []

    def need(cond, msg):
        if not cond:
            problems.append(msg)

    need(tm["gbm_situation"]["accuracy"] > tm["lookup_script"]["accuracy"] > tm["logreg_situation"]["accuracy"],
         "expected GB > game-script lookup > logistic regression in accuracy")
    need(c["gbm_vs_lookup_script_accuracy"]["lo"] > 0, "GB should beat the game-script lookup with a CI above 0")
    need(c["gbm_vs_lookup_script_logloss"]["hi"] < 0, "GB log loss should be below the game-script lookup")
    need(c["logreg_vs_lookup_script_accuracy"]["hi"] < 0, "logistic regression should trail the game-script lookup")
    need(c["formation_gain_accuracy"]["lo"] > 0, "formation features should add accuracy")
    need(tm["gbm_formation"]["accuracy"] == max(t["accuracy"] for t in r["test_metrics"]),
         "GB + formation should be the most accurate method")
    need(tm["lookup_script"]["accuracy"] - tm["lookup"]["accuracy"] > 0.03,
         "game script should add >3 points to the plain lookup")
    sh = r["sanity"]["label_shuffle_control"]
    need(abs(sh["accuracy"] - tm["majority"]["accuracy"]) < 0.01 and sh["roc_auc"] < 0.55,
         "label-shuffle control should be at chance level")
    gaps = [abs(p - o) for cur in r["calibration"].values() for p, o in zip(cur["pred"], cur["obs"])]
    need(max(gaps) < 0.06, "calibration gaps should all be under 6 points")
    need({x["label"] for x in r["importance"][:3]} == {"Down", "Yards to go", "Score difference"},
         "top three features should be Down, Yards to go, Score difference")
    need(max(t["gbm_situation"] for t in r["per_season"]) - min(t["gbm_situation"] for t in r["per_season"]) < 0.02,
         "GB accuracy should be stable across the two test seasons")
    need(all(t["gbm_situation"] > t["lookup_script"] for t in r["per_season"]),
         "GB should beat the game-script lookup in each test season")
    sl = {s["slice"]: s for s in r["slices"]}
    need("1st down, 10 to go" in sl and sl["1st down, 10 to go"]["gbm"] < 0.65,
         "1st & 10 should be present and a weak spot (<65%)")
    need("3rd & long (8+)" in sl, "the 3rd & long slice should be present")
    if problems:
        print("The page text no longer matches the results. Review the prose in build_site.py:", file=sys.stderr)
        for p in problems:
            print(f"  - {p}", file=sys.stderr)
        sys.exit(1)


def png_size(name):
    """Pixel size of a results figure (read from the PNG header), so the page reserves space and never jumps."""
    try:
        w, h = struct.unpack(">II", (ROOT / "results" / "figures" / name).read_bytes()[16:24])
        return int(w), int(h)
    except (OSError, struct.error):
        return None


def img(name, alt):
    size = png_size(name)
    dims = f' width="{size[0]}" height="{size[1]}"' if size else ""
    return f'<img src="figures/{name}" alt="{html.escape(alt)}"{dims} loading="lazy" decoding="async">'


def table(headers, rows, cls="", highlight=()):
    """Accessible table: header cells scoped to columns, first cell of each row is a row header."""
    head = "".join(f'<th scope="col">{h}</th>' for h in headers)
    body = "".join(
        ("<tr class='hl'>" if row[0] in highlight else "<tr>")
        + f'<th scope="row">{row[0]}</th>' + "".join(f"<td>{c}</td>" for c in row[1:]) + "</tr>"
        for row in rows)
    return (f'<div class="tablewrap" tabindex="0" role="region" aria-label="Scrollable table">'
            f'<table class="{cls}"><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>')


def details(title, inner):
    return f'<details><summary>{title}</summary><div class="dbody">{inner}</div></details>'


CSS = """
:root{color-scheme:light dark;
--on-accent:#fff;--bg:#fafaf8;--surface:#fff;--ink:#16181d;--ink2:#4a5058;--line:#e1e4e8;--accent:#1a62c4;--accent-soft:#eaf2fd;
--r:10px;--shadow:0 1px 2px rgba(20,24,30,.06)}
@media (prefers-color-scheme:dark){:root{--bg:#0e1013;--surface:#171a1f;--ink:#eceef1;--ink2:#a6acb5;--line:#2a2f36;
--accent:#74b3ff;--on-accent:#0e1013;--accent-soft:#12233a;--shadow:none}}
*{box-sizing:border-box}
html{scroll-behavior:auto;-webkit-text-size-adjust:100%}
@media (prefers-reduced-motion:no-preference){html{scroll-behavior:smooth}}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.65 system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
-webkit-font-smoothing:antialiased}
.wrap{max-width:960px;margin:0 auto;padding:0 20px}
a{color:var(--accent);text-underline-offset:2px}
:focus-visible{outline:3px solid var(--accent);outline-offset:2px;border-radius:4px}
.skip{position:absolute;left:-999px;top:8px;background:var(--surface);padding:8px 12px;border-radius:6px;z-index:20}
.skip:focus{left:12px}
.sr{position:absolute;width:1px;height:1px;overflow:hidden;clip:rect(0 0 0 0);white-space:nowrap}

/* hero */
.hero{padding:44px 0 28px}
.eyebrow{margin:0 0 10px;font-size:.8rem;font-weight:600;letter-spacing:.08em;text-transform:uppercase;color:var(--accent)}
h1{font-size:clamp(1.8rem,4.6vw,2.7rem);line-height:1.12;letter-spacing:-.02em;margin:0 0 14px;max-width:26ch}
.links{margin:0 0 10px;font-weight:600;font-size:.95rem}
.lede{font-size:1.1rem;color:var(--ink2);max-width:60ch;margin:0 0 22px}
.answer{background:var(--accent-soft);border-left:4px solid var(--accent);border-radius:0 var(--r) var(--r) 0;padding:16px 20px;max-width:72ch}
.answer p{margin:0}
.answer p+p{margin-top:8px}
.stats{display:grid;grid-template-columns:repeat(4,1fr);gap:12px;margin:20px 0 6px;padding:0;list-style:none}
.stat{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:14px 14px 12px;box-shadow:var(--shadow)}
.stat.main{border-color:var(--accent);border-width:2px;padding:13px 13px 11px}
.stat b{display:block;font-size:2rem;line-height:1.1;letter-spacing:-.02em;font-variant-numeric:tabular-nums}
.stat .t{display:block;font-weight:600;font-size:.92rem;margin-top:4px}
.stat .s{display:block;color:var(--ink2);font-size:.82rem;line-height:1.35;margin-top:2px}
.cap{color:var(--ink2);font-size:.85rem;margin:6px 0 0}

/* sticky section nav */
.toc{position:sticky;top:0;z-index:10;background:color-mix(in srgb,var(--bg) 92%,transparent);
backdrop-filter:blur(8px);border-bottom:1px solid var(--line)}
.toc ul{display:flex;gap:2px;list-style:none;margin:0 auto;padding:6px 20px;max-width:960px;overflow-x:auto;scrollbar-width:none}
.toc ul::-webkit-scrollbar{display:none}
.toc a{display:block;padding:8px 11px;border-radius:999px;font-size:.88rem;font-weight:500;color:var(--ink2);text-decoration:none;white-space:nowrap}
.toc a:hover{color:var(--ink);background:var(--accent-soft)}
.toc a[aria-current]{color:var(--accent);background:var(--accent-soft);font-weight:600}

/* content */
main{padding-bottom:48px}
section{scroll-margin-top:64px;padding-top:44px}
h2{font-size:1.5rem;line-height:1.25;letter-spacing:-.01em;margin:0 0 14px;display:flex;gap:12px;align-items:baseline}
h2 .num{flex:none;font-size:.85rem;font-weight:700;color:var(--accent);background:var(--accent-soft);
width:1.9rem;height:1.9rem;border-radius:50%;display:inline-grid;place-items:center;transform:translateY(-2px)}
h3{font-size:1.05rem;line-height:1.3;margin:28px 0 8px}
p,li{max-width:68ch}
p{margin:0 0 12px}
ul,ol{padding-left:1.25rem;margin:0 0 12px}
li{margin-bottom:6px}
li::marker{color:var(--ink2)}
code{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:.88em;background:var(--accent-soft);
padding:.1em .35em;border-radius:4px}
pre{background:var(--surface);border:1px solid var(--line);border-radius:var(--r);padding:14px 16px;overflow-x:auto;
font-size:.82rem;line-height:1.55;margin:0 0 12px}
pre code{background:none;padding:0;font-size:inherit}
.note{color:var(--ink2);font-size:.88rem}
p.note{margin-top:6px}

/* tables */
.tablewrap{overflow-x:auto;margin:10px 0 14px;border:1px solid var(--line);border-radius:var(--r);background:var(--surface)}
table{border-collapse:collapse;width:100%;font-size:.88rem;font-variant-numeric:tabular-nums}
th,td{padding:9px 12px;border-bottom:1px solid var(--line);text-align:right;white-space:nowrap}
tbody tr:last-child>*{border-bottom:0}
thead th{font-weight:600;color:var(--ink2);font-size:.8rem;background:color-mix(in srgb,var(--ink) 3%,var(--surface))}
tbody th{text-align:left;font-weight:500;white-space:normal;min-width:9rem}
thead th:first-child{text-align:left}
tr.hl>*{background:var(--accent-soft);font-weight:600}
.compact th,.compact td{padding:7px 8px;font-size:.82rem}
.llast td:last-child,.llast th:last-child,.l2 td:nth-child(2),.l2 th:nth-child(2){text-align:left}
.prose td,.prose thead th{white-space:normal;text-align:left;vertical-align:top}
.prose tbody th{font-weight:600;vertical-align:top;width:7.5rem;min-width:0}

/* disclosure */
details{border:1px solid var(--line);border-radius:var(--r);background:var(--surface);margin:12px 0}
summary{cursor:pointer;padding:12px 16px;min-height:44px;font-weight:600;font-size:.95rem;list-style:none;display:flex;align-items:center;gap:10px}
summary::-webkit-details-marker{display:none}
summary::before{content:"";width:.5rem;height:.5rem;border-right:2px solid var(--ink2);border-bottom:2px solid var(--ink2);
transform:rotate(-45deg);transition:transform .15s;flex:none;margin-right:2px}
details[open]>summary::before{transform:rotate(45deg)}
details[open]>summary{border-bottom:1px solid var(--line)}
.dbody{padding:4px 16px 12px}
.dbody .tablewrap{border:0;border-radius:0;margin:6px -16px 8px;background:none;border-radius:0}
.dbody pre{border:0;padding-left:0;padding-right:0;background:none}

/* the 'show the steps' button-style disclosure */
details.btn{border:2px solid var(--accent);background:var(--accent-soft)}
details.btn>summary{color:var(--accent);font-size:1rem;padding:14px 18px}
details.btn>summary .when-open{display:none}
details.btn[open]>summary .when-open{display:inline}
details.btn[open]>summary .when-closed{display:none}
details.btn[open]>summary{border-bottom-color:var(--accent)}
details.btn .dbody{background:var(--surface);padding:10px 18px 14px;border-radius:0 0 8px 8px}
.steps{padding-left:1.4rem}
.steps>li{margin-bottom:14px;padding-left:4px}
dl{margin:8px 0 0}
dt{font-weight:600;margin-top:10px}
dd{margin:2px 0 0;max-width:68ch;color:var(--ink2)}
.btnlink{display:inline-block;margin-top:12px;padding:10px 18px;border-radius:999px;background:var(--accent);
color:var(--on-accent);font-weight:600;font-size:.95rem;text-decoration:none}
.btnlink:hover{filter:brightness(1.08)}
.btnlink.alt{background:transparent;color:var(--accent);border:2px solid var(--accent);padding:8px 16px;margin-left:8px}
table.filemap th[scope=row]{width:26%;white-space:normal}
table.filemap td{overflow-wrap:anywhere;text-align:left;white-space:normal}
table.filemap th{text-align:left}
.filemap-intro{margin-bottom:0}
@media(max-width:640px){
table.filemap,table.filemap tbody,table.filemap tr,table.filemap th,table.filemap td{display:block;width:100%}
table.filemap thead{display:none}
table.filemap tr{padding:8px 0;border-bottom:1px solid var(--line)}
table.filemap th[scope=row],table.filemap td{border:0;padding:2px 0}
table.filemap th[scope=row]{width:100%}
}
a.gh code{font-size:.85em}
h3[id],details[id]{scroll-margin-top:64px}

/* figures */
figure{margin:14px 0 18px}
.figbox{background:#fff;border:1px solid var(--line);border-radius:var(--r);padding:10px}
figure img{display:block;width:100%;height:auto;margin:0 auto}
figcaption{color:var(--ink2);font-size:.85rem;margin-top:8px;max-width:68ch}
.figpair{display:grid;grid-template-columns:1fr 1fr;gap:16px;align-items:start}
.figpair figure{margin:14px 0 8px}

.callout{background:var(--surface);border:1px solid var(--line);border-left:4px solid var(--accent);
border-radius:0 var(--r) var(--r) 0;padding:12px 16px;margin:14px 0}
.callout p:last-child{margin:0}
.pill{display:inline-block;font-size:.75rem;font-weight:600;padding:1px 8px;border-radius:999px;background:var(--accent-soft);color:var(--accent);vertical-align:1px}
footer{border-top:1px solid var(--line);padding:22px 0 40px;color:var(--ink2);font-size:.85rem}
footer p{max-width:none}

@media (max-width:760px){
body{font-size:16.5px}
.hero{padding:28px 0 20px}
.stats{grid-template-columns:1fr 1fr}
.stat b{font-size:1.7rem}
.figpair{grid-template-columns:1fr}
section{padding-top:36px}
h2{font-size:1.3rem}
}
@media print{
.toc,.skip{display:none}
body{background:#fff;color:#000;font-size:11pt}
details>*{display:block}
details:not([open])>.dbody{display:block}
section{padding-top:18px;break-inside:auto}
figure,.tablewrap{break-inside:avoid}
a{color:inherit}
}
"""

SCRIPT = """
(function(){
  function openFor(id){
    var el=document.getElementById(id); if(!el)return;
    var d=el.tagName==='DETAILS'?el:el.closest('details');
    if(d&&!d.open){d.open=true;}
    el.scrollIntoView();
  }
  document.addEventListener('click',function(e){
    var a=e.target.closest&&e.target.closest('a[href^="#"]'); if(!a||a.getAttribute('href').length<2)return;
    var el=document.getElementById(a.getAttribute('href').slice(1));
    if(el&&(el.tagName==='DETAILS'||el.closest('details'))){e.preventDefault();history.replaceState(null,'',a.getAttribute('href'));openFor(el.id);}
  });
  if(location.hash.length>1)openFor(decodeURIComponent(location.hash.slice(1)));
})();
(function(){
  /* Served from <user>.github.io/<repo>/ ? Then link to github.com/<user>/<repo> automatically. */
  var m=location.hostname.match(/^([^.]+)\\.github\\.io$/i), repo=location.pathname.split('/').filter(Boolean)[0];
  if(m&&repo){
    var url='https://github.com/'+m[1]+'/'+repo, s=document.getElementById('repo-link'), c=document.getElementById('code-link');
    if(s){var a=document.createElement('a');a.href=url;a.textContent='GitHub repository';s.replaceWith(a);}
    if(c){c.querySelector('a').href=url;c.hidden=false;}
    var b=document.getElementById('repo-btn'); if(b){b.href=url;b.hidden=false;}
    [].forEach.call(document.querySelectorAll('a.gh[data-path]'),function(g){g.href=url+'/'+g.dataset.kind+'/main/'+g.dataset.path;});
  }
})();
(function(){
  var nav=document.querySelector('.toc ul'); if(!nav||!('IntersectionObserver' in window))return;
  var links=[].slice.call(nav.querySelectorAll('a')), byId={};
  links.forEach(function(a){byId[a.getAttribute('href').slice(1)]=a});
  var io=new IntersectionObserver(function(entries){
    entries.forEach(function(e){
      if(!e.isIntersecting)return;
      links.forEach(function(a){a.removeAttribute('aria-current')});
      var a=byId[e.target.id]; if(!a)return;
      a.setAttribute('aria-current','true');
      nav.scrollLeft=a.offsetLeft-nav.clientWidth/2+a.offsetWidth/2;
    });
  },{rootMargin:'-15% 0px -75% 0px'});
  [].forEach.call(document.querySelectorAll('main section[id]'),function(s){io.observe(s)});
})();
"""


def build(r, repo_url=""):
    repo_url = validate_repo_url(repo_url)
    tm = {t["key"]: t for t in r["test_metrics"]}
    check_claims(r, tm)
    c = r["comparisons"]
    sp, cfg = r["splits"], r["config"]
    base = r["slice_baseline"]
    base_label = {"lookup": "the plain lookup table", "lookup_script": "the game-script lookup table"}[base]

    # ---- narrative numbers, all computed from results.json ---------------------
    slices = sorted(r["slices"], key=lambda s: s["gbm"] - s[base], reverse=True)
    top = slices[:2]
    bottom = [s for s in sorted(r["slices"], key=lambda s: s["gbm"] - s[base]) if s["n_plays"] >= 3000][:3]
    first_down = next(s for s in r["slices"] if s["slice"] == "1st down, 10 to go")
    third_long = next(s for s in r["slices"] if s["slice"] == "3rd & long (8+)")
    share_first = first_down["n_plays"] / sp["test"]["n_plays"]
    cal_gap = max(abs(p - o) for cur in r["calibration"].values() for p, o in zip(cur["pred"], cur["obs"]))
    gain_script = c["gbm_vs_lookup_script_accuracy"]
    gain_basic = c["gbm_vs_lookup_accuracy"]
    script_gain = tm["lookup_script"]["accuracy"] - tm["lookup"]["accuracy"]
    share_explained = script_gain / (tm["gbm_situation"]["accuracy"] - tm["lookup"]["accuracy"])
    sh = r["sanity"]["label_shuffle_control"]
    v = r["versions"]
    seasons_txt = f"{min(sp['test']['seasons'])}&ndash;{max(sp['test']['seasons'])}"
    n_test = sp["test"]["n_plays"]
    gbm, maj = tm["gbm_situation"], tm["majority"]
    n_correct = round(gbm["accuracy"] * n_test)
    n_tune = {k: len(v) for k, v in r["tuning"]["all"].items()}
    ll_right, ll_wrong = -math.log(0.97), -math.log(0.03)
    per_season_data = r["data_report"]["per_season"]
    n_kept = sum(d["rows_final"] for d in per_season_data.values())
    dropped_total = sum(d["dropped_missing_values"] for d in per_season_data.values())
    raw_total = sum(d["rows_raw"] for d in per_season_data.values())
    drop_txt = ("No plays had to be dropped for missing values." if dropped_total == 0
                else f"{num(dropped_total)} plays were dropped for missing values across all seasons.")

    # ---- tables ---------------------------------------------------------------
    order = ["majority", "rule", "lookup", "lookup_script", "logreg_situation", "gbm_situation",
             "logreg_formation", "gbm_formation"]
    f3 = lambda x: "n/a" if x is None else f"{x:.3f}"
    results_rows = []
    for k in order:
        t = tm[k]
        results_rows.append([t["name"],
                             f"{pct(t['accuracy'])} <span class='note'>({pct(t['acc_ci']['lo'])}&ndash;{pct(t['acc_ci']['hi'])})</span>",
                             pct(t["balanced_accuracy"]), f3(t["f1_macro"]), f3(t["roc_auc"]), f3(t["log_loss"]), f3(t["brier"])])
    results_table = table(["Method", "Accuracy (95% CI)", "Balanced acc.", "Macro-F1", "ROC-AUC", "Log loss", "Brier"],
                          results_rows, highlight=(tm["gbm_situation"]["name"],))

    def cmp_row(label, key_acc, key_ll=None):
        a = c[key_acc]
        row = [label, f"{pts(a['diff'])} pts", ci_pts(a)]
        if key_ll:
            ll = c[key_ll]
            row += [f"{ll['diff']:+.3f}", ci_raw(ll)]
        else:
            row += ["n/a", "n/a"]
        return row

    cmp_table = table(
        ["Comparison (same test plays)", "Accuracy diff.", "95% CI", "Log-loss diff.", "95% CI"],
        [cmp_row("Gradient boosting vs. always-majority", "gbm_vs_majority_accuracy"),
         cmp_row("Gradient boosting vs. hand-written rule", "gbm_vs_rule_accuracy"),
         cmp_row("Gradient boosting vs. basic lookup table", "gbm_vs_lookup_accuracy", "gbm_vs_lookup_logloss"),
         cmp_row("Gradient boosting vs. lookup + game script", "gbm_vs_lookup_script_accuracy", "gbm_vs_lookup_script_logloss"),
         cmp_row("Logistic regression vs. lookup + game script", "logreg_vs_lookup_script_accuracy", "logreg_vs_lookup_script_logloss"),
         cmp_row("Gradient boosting vs. logistic regression", "gbm_vs_logreg_accuracy", "gbm_vs_logreg_logloss"),
         cmp_row("Adding formation to gradient boosting", "formation_gain_accuracy", "formation_gain_logloss")])

    seasons_table = table(
        ["Test season", "Plays", "Majority", "Basic lookup", "Lookup + script", "Logistic reg.", "Grad. boosting", "GB + formation"],
        [[s["season"], num(s["n_plays"]), pct(s["majority"]), pct(s["lookup"]), pct(s["lookup_script"]),
          pct(s["logreg_situation"]), pct(s["gbm_situation"]), pct(s["gbm_formation"])] for s in r["per_season"]])

    slice_rows = [[s["slice"], num(s["n_plays"]), pct(s["pass_rate"], 0), pct(s[base]), pct(s["gbm"]), pts(s["gbm"] - s[base])]
                  for s in sorted(r["slices"], key=lambda s: s["gbm"] - s[base], reverse=True)]
    slice_table_html = table(["Situation", "Plays", "Actual pass rate", "Lookup baseline acc.", "Grad. boosting acc.", "Gain (pts)"],
                             slice_rows)

    data_rows = []
    for s in sorted(per_season_data, key=int):
        d = per_season_data[s]
        data_rows.append([s, num(d["rows_raw"]), num(d["after_regular_season"]), num(d["after_run_or_pass"]),
                          num(d["after_regulation_only"]), num(d["after_downs_1_to_3"]),
                          num(d["dropped_missing_values"]), num(d["rows_final"])])
    data_table = table(["Season", "All plays", "Regular season", "Run/pass", "Regulation", "Downs 1-3", "Dropped (missing)", "Used"],
                       data_rows, cls="compact")

    split_table = table(
        ["Split", "Seasons", "Games", "Plays", "Pass share", "Used for"],
        [["Train", f"{min(sp['train']['seasons'])}-{max(sp['train']['seasons'])}", num(sp["train"]["n_games"]),
          num(sp["train"]["n_plays"]), pct(sp["train"]["pass_rate"]), "Fit the models"],
         ["Validation", f"{sp['validation']['seasons'][0]}", num(sp["validation"]["n_games"]),
          num(sp["validation"]["n_plays"]), pct(sp["validation"]["pass_rate"]), "Choose hyperparameters"],
         ["Test", f"{min(sp['test']['seasons'])}-{max(sp['test']['seasons'])}", num(sp["test"]["n_games"]),
          num(sp["test"]["n_plays"]), pct(sp["test"]["pass_rate"]), "Final score, used once"]], cls="compact llast")

    tune_rows = []
    for key, label in (("logreg_situation", "Logistic regression"), ("gbm_situation", "Gradient boosting"),
                       ("logreg_formation", "Logistic regression + formation"), ("gbm_formation", "Gradient boosting + formation")):
        recs = r["tuning"]["all"][key]
        best = r["tuning"]["best"][key]
        lls = [x["val_log_loss"] for x in recs]
        tune_rows.append([label, ", ".join(f"{k}={v}" for k, v in best.items()),
                          f"{min(lls):.4f}", f"{min(lls):.4f} to {max(lls):.4f}"])
    tune_table = table(["Model", "Chosen setting", "Validation log loss", "Range over settings tried"], tune_rows, cls="l2")

    models_table = table(
        ["<span class='sr'>Aspect</span>", "Logistic regression", "Gradient boosting (chosen)"], cls="prose", rows=[
            ["What it is", "A weighted sum of the inputs, turned into a probability.",
             "Many small decision trees, each correcting the previous ones (scikit-learn <code>HistGradientBoostingClassifier</code>)."],
            ["Strengths", "Fast, transparent, hard to overfit, usually well calibrated.",
             "Finds non-linear effects and interactions by itself; trains in seconds on 250k rows."],
            ["Weaknesses", "Only straight-line effects unless I hand-build the interactions.",
             "Harder to explain, more settings to tune, can overfit if not controlled."],
            ["Setup", "Standardized inputs, one-hot down and quarter, three hand-built features; regularization tuned on validation.",
             "Raw inputs; learning rate and tree size tuned on validation; number of trees by early stopping."]])

    checks = r.get("data_checks") or {}
    own_checks = ""
    if checks:
        ys = sorted(checks, key=int)
        games = {y: checks[y]["games"] for y in ys}
        expected = {y: (256 if int(y) <= 2020 else 272) for y in ys}
        off = {y: g for y, g in games.items() if g != expected[y]}
        if not off:
            sched = ("Every season has exactly the number of games its schedule implies: 256 a year through 2020, "
                     "272 from 2021, when the season grew to 17 games.")
        elif off == {"2022": 271}:
            sched = ("Every season has exactly the number of games its schedule implies (256 a year through 2020, 272 from "
                     "2021, when the season grew to 17 games), except 2022 with 271: the league cancelled the Bills&ndash;Bengals "
                     "game that year and never replayed it.")
        else:
            sched = f"Games per season range from {min(games.values())} to {max(games.values())}."
        rates = [checks[y]["pass_rate"] for y in ys]
        own_checks = (f"<li><b>I checked it myself.</b> {sched} {drop_txt} The share of passes is steady from season to "
                      f"season ({pct(min(rates))}&ndash;{pct(max(rates))}), so no season looks broken or mislabeled.</li>")

    calc_steps = f"""
<ol class="steps">
<li><b>Start from raw plays.</b> The code downloads one file per season. Together they hold {num(raw_total)} plays. The filters in Section 2 keep {num(n_kept)} run and pass plays on 1st&ndash;3rd down in regulation. Each kept play becomes one row of numbers: the 11 pre-snap inputs and a label.</li>
<li><b>Label each play.</b> Pass = 1, run = 0 (a scramble counts as a pass).</li>
<li><b>Split by season.</b> Train: {num(sp['train']['n_plays'])} plays ({min(sp['train']['seasons'])}&ndash;{max(sp['train']['seasons'])}). Validation: {num(sp['validation']['n_plays'])} ({sp['validation']['seasons'][0]}). Test: {num(n_test)} ({seasons_txt}). The test rows are not touched until step 5.</li>
<li><b>Choose settings on the validation season.</b> Each model has a few settings: {n_tune['logreg_situation']} regularization strengths for logistic regression, {n_tune['gbm_situation']} learning-rate and tree-size combinations for boosting. For each setting the code fits on the training seasons, predicts the validation season, computes log loss, and keeps the setting with the lowest value.</li>
<li><b>Fit the final models once and predict the test seasons.</b> With the chosen settings, each model is refit on training plus validation ({num(sp['train']['n_plays'] + sp['validation']['n_plays'])} plays). For each of the {num(n_test)} test plays it outputs P(pass), and the play is called &ldquo;pass&rdquo; when P(pass) is 0.5 or higher. The non-AI baselines make their calls from tables or rules built from the same training plays.</li>
<li><b>Score the calls</b> (all on the test plays):
<dl>
<dt>Accuracy</dt><dd>Correct calls divided by all plays. Gradient boosting: {num(n_correct)} / {num(n_test)} = {pct(gbm['accuracy'])}. Always guessing &ldquo;pass&rdquo;: {pct(maj['accuracy'])}.</dd>
<dt>Balanced accuracy</dt><dd>The average of &ldquo;share of real passes caught&rdquo; and &ldquo;share of real runs caught&rdquo;. Always-pass scores {pct(maj['balanced_accuracy'])} by construction; gradient boosting scores {pct(gbm['balanced_accuracy'])}.</dd>
<dt>Macro-F1</dt><dd>An F1 score (a balance of precision and recall) computed for passes and for runs separately, then averaged. Gradient boosting: {gbm['f1_macro']:.3f}.</dd>
<dt>Log loss</dt><dd>For each play, take &minus;ln of the probability the model gave to what actually happened, then average. Example: a play called 97% pass costs {ll_right:.2f} if it was a pass and {ll_wrong:.2f} if it was a run, so confident mistakes cost far more than hedged ones. Gradient boosting: {gbm['log_loss']:.3f}. Always-pass: {maj['log_loss']:.3f}.</dd>
<dt>Brier score</dt><dd>The average of (probability &minus; outcome)&sup2;, with outcome 1 for a pass and 0 for a run. Lower is better. Gradient boosting: {gbm['brier']:.3f}.</dd>
<dt>ROC-AUC</dt><dd>The chance that a randomly chosen pass gets a higher P(pass) than a randomly chosen run. 0.5 is a coin flip and 1.0 is perfect. Gradient boosting: {gbm['roc_auc']:.3f}.</dd>
</dl></li>
<li><b>Put error bars on the numbers.</b> The test plays come from {num(sp['test']['n_games'])} games. The code draws {num(cfg['n_boot'])} random samples of {num(sp['test']['n_games'])} games (with replacement), recomputes the metric on each, sorts the results, and reports the 2.5th and 97.5th percentiles as the 95% interval. For gradient boosting accuracy that is {pct(gbm['acc_ci']['lo'])}&ndash;{pct(gbm['acc_ci']['hi'])}. To compare two methods, both are scored on the same resampled games and the difference is taken each time. If the interval for the difference excludes zero, the gap is unlikely to be an accident of which games were sampled.</li>
<li><b>How the baselines work.</b> Always-pass needs no calculation. The rule of thumb is a few fixed if/then rules. The lookup table gives each situation (down, distance band, field zone) the pass rate (passes + 20 &times; overall pass rate) / (plays + 20), so rarely seen situations lean toward the overall rate. The game-script version also splits by score margin and clock.</li>
<li><b>Run the sanity checks.</b> <i>Label shuffle:</i> shuffle the training-plus-validation labels, fit the same model, score it on the real test plays. It should be at chance, and it is ({pct(sh['accuracy'])} accuracy, ROC-AUC {sh['roc_auc']:.2f}). <i>Permutation importance:</i> on 20,000 random test plays, shuffle one input at a time (5 times each) and record how much log loss rises. A big rise means the model leans on that input.</li>
<li><b>Slice for failures.</b> Accuracy is recomputed inside subsets of plays, such as 1st and 10, using the same predictions.</li>
<li><b>Save everything in one file.</b> Every number goes to <code>results/results.json</code>. This page is generated from that file, and the build stops if a sentence no longer matches the numbers. To redo all of it: <code>python run_experiment.py --use-processed</code>.</li>
</ol>
"""

    tests_n = count_tests()
    repo_base = html.escape(repo_url.rstrip("/"))

    def gh(path, kind):
        """A link to a file or folder in the repo. Without a known URL the page's script fills in the href."""
        href = f' href="{repo_base}/{kind}/main/{path}"' if repo_url else ""
        return f'<a class="gh" data-path="{path}" data-kind="{kind}"{href}><code>{path}</code></a>'

    repo_button = (f'<a class="btnlink" href="{repo_base}">Open the GitHub repository &rarr;</a>' if repo_url else
                   '<a class="btnlink gh-root" id="repo-btn" hidden href="#reproduce">Open the GitHub repository &rarr;</a>')
    demo_path = ROOT / "results" / "predict_demo.txt"
    demo = html.escape(demo_path.read_text()) if demo_path.exists() else ""
    importance_note = ", ".join(x["label"].lower() for x in r["importance"][:3])

    nav = [("problem", "Problem"), ("data", "Data"), ("models", "Models"), ("baselines", "Baselines"),
           ("evaluation", "Evaluation"), ("results", "Results"), ("failures", "Failures"), ("errors", "Errors"),
           ("limits", "Limits"), ("conclusions", "Conclusions"), ("reproduce", "Code &amp; data")]
    nav_html = "".join(f'<li><a href="#{i}">{t}</a></li>' for i, t in nav)

    code_link = (f'<p class="links"><a href="{html.escape(repo_url)}">Code, tests and README on GitHub &rarr;</a></p>'
                 if repo_url else
                 '<p class="links" id="code-link" hidden><a href="#">Code, tests and README on GitHub &rarr;</a></p>')
    hero = f"""
<header class="hero"><div class="wrap">
<p class="eyebrow">HW 4 &middot; AI-assisted machine learning project</p>
<h1>Can machine learning predict run vs. pass in the NFL?</h1>
{code_link}<p class="lede">Before every snap a defense guesses whether the offense will run or pass. Can a model make that guess from the game situation alone, and does it beat a smart non-AI table?</p>
<div class="answer">
<p><b>Short answer: yes, but modestly.</b> Gradient boosting calls the play correctly <b>{pct(tm['gbm_situation']['accuracy'])}</b> of the time on {num(sp['test']['n_plays'])} plays from {seasons_txt} that it never saw, versus {pct(tm['majority']['accuracy'])} for always guessing &ldquo;pass&rdquo;.</p>
<p>Against the fairest non-AI baseline, a lookup table that also knows the score and clock ({pct(tm['lookup_script']['accuracy'])}), the edge is <b>{pts(gain_script['diff'])} points</b> (95% CI {ci_pts(gain_script)}). About {share_explained:.0%} of the gain over a naive table is simply knowing the game situation, which a good coach already does.</p>
</div>
<ul class="stats">
<li class="stat main"><b>{pct(tm['gbm_situation']['accuracy'])}</b><span class="t">Gradient boosting</span><span class="s">Situation only (the headline model)</span></li>
<li class="stat"><b>{pct(tm['lookup_script']['accuracy'])}</b><span class="t">Best non-AI baseline</span><span class="s">Lookup table + score and clock</span></li>
<li class="stat"><b>{pct(tm['majority']['accuracy'])}</b><span class="t">Always guess &ldquo;pass&rdquo;</span><span class="s">The floor: no information used</span></li>
<li class="stat"><b>{pct(tm['gbm_formation']['accuracy'])}</b><span class="t">Boosting + formation</span><span class="s">Once shotgun / no-huddle is visible</span></li>
</ul>
<p class="cap">Accuracy on the {seasons_txt} test plays, which were used once, after every choice was made.</p>
<a class="btnlink" href="#calc-steps">See how these numbers were calculated &darr;</a>
<a class="btnlink alt" href="#reproduce">Code, data and tests &darr;</a>
</div></header>
<nav class="toc" aria-label="Sections"><ul>{nav_html}</ul></nav>
"""

    main = f"""
<section id="problem">
<h2><span class="num">1</span>The problem and why it is an AI/ML problem</h2>
<p><b>Task.</b> Given the down, distance, field position, score, clock and timeouts, predict whether the next play is a run or a pass. Defensive coordinators shape personnel and coverage around this guess, and analysts use it to judge how surprising a call was.</p>
<p><b>Why ML.</b> This is supervised classification on tabular data: hundreds of thousands of past plays, each labeled by what the offense actually did, and no formula for the answer. The effects interact (needing 10 yards means something different when trailing late than when tied early), which is where learned models can help.</p>
<p><b>Can it be done without AI?</b> Partly. Coaches have long used rules of thumb and scouting tables. ML could improve on them by learning the cut-offs and interactions from data instead of hand-set thresholds, and by giving probabilities instead of a yes/no. So the real question is not &ldquo;does ML beat guessing?&rdquo; but &ldquo;does it beat a smart human-style table, and by how much?&rdquo; Section 4 describes four non-AI baselines.</p>

<h3>Why this was an interesting thing to analyze</h3>
<ul>
<li><b>It is a real decision made under uncertainty.</b> Before every snap a defense bets on run or pass. The task is concrete enough to explain without football knowledge, and every play has an objective answer.</li>
<li><b>ML has to beat real expertise, not a coin flip.</b> Football people already have strong instincts and tables. That makes the question honest: the modest edge I found is more informative than an impressive-looking number against a weak baseline.</li>
<li><b>The ceiling is built in.</b> Offenses try not to be predictable, so no model can approach 100%. The interesting part is <i>where</i> the model helps and where the game's own unpredictability wins (Section 7).</li>
<li><b>The data fits a fair test.</b> Ten seasons of public, chronological plays let me train on the past and predict the future, which is how a real forecasting tool would be used, and anyone can rerun the whole study.</li>
</ul>
</section>

<section id="data">
<h2><span class="num">2</span>Data</h2>
<p><b>Source.</b> nflverse / nflfastR play-by-play data, one row per play: <a href="https://github.com/nflverse/nflverse-data/releases/tag/pbp">github.com/nflverse/nflverse-data</a>, produced by the <a href="https://github.com/nflverse/nflfastR">nflfastR</a> project (MIT license, from nfl.com). The code in the repository downloads regular seasons {min(cfg['train_seasons'])}&ndash;{max(cfg['test_seasons'])}; nothing was collected by hand.</p>
<p><b>Labels.</b> Free and objective: a play is a <b>pass</b> if its type is pass or the quarterback scrambled (the call was a pass), otherwise a <b>run</b>.</p>
<p><b>What I kept.</b> {num(n_kept)} regular-season run and pass plays on 1st&ndash;3rd down in regulation. I dropped punts, kicks, kneel-downs, spikes, plays erased by a penalty, overtime (the clocks restart) and 4th downs (teams only run or pass then when they choose to go for it, a self-selected situation).</p>
{details("Rows removed by each filter, per season", data_table + f'<p class="note">{drop_txt} The cleaned table is committed to the repository as the evaluation data.</p>')}

<h3>Why I trust this data source</h3>
<ul>
<li><b>It comes from the league's own records.</b> nflfastR collects play-by-play from the NFL's official game data (nfl.com). It is not assembled from third-party or hand-entered records.</li>
<li><b>It is open and inspectable.</b> The code and data are public under the MIT license, with a public bug tracker and change log, so errors get reported and fixed in the open. The package is also published on CRAN, R's main package repository.</li>
<li><b>It has an established, named maintainer team.</b> The nflverse project is run by identifiable analysts (Sebastian Carl and Ben Baldwin among them), builds on the earlier nflscrapR project, and refreshes the data nightly during the season. It also publishes an official citation, so it can be cited like academic software.</li>
<li><b>I use only plain facts from it.</b> Down, distance, yard line, clock, score and timeouts are recorded mechanically for every play. I avoided the project's own model outputs (expected points, win probability), whose errors could leak into mine.</li>
{own_checks}
<li><b>Where it can still be wrong.</b> Details coded by people, such as the play type, can occasionally be wrong or corrected later. To make my results repeatable anyway, I store a fingerprint (SHA-256) of every raw file used and commit the cleaned table.</li>
</ul>
<p class="note">Sources: <a href="https://github.com/nflverse/nflfastR">nflfastR on GitHub</a> (license, data and change log), <a href="https://cran.r-project.org/web/packages/nflfastR/index.html">nflfastR on CRAN</a> (&ldquo;play-by-play data from nfl.com&rdquo;, maintainers, citation).</p>

<h3>What the AI solution takes in and produces</h3>
<ul>
<li><b>Input (known before the snap):</b> down, yards to go, yards from the end zone, quarter, seconds left in the game and half, score difference, both teams' timeouts, goal-to-go, home or away.</li>
<li><b>Output:</b> the probability that the play is a pass; 0.5 or higher means &ldquo;pass&rdquo;.</li>
<li><b>Learns from:</b> {num(sp['train']['n_plays'] + sp['validation']['n_plays'])} labeled plays from {min(cfg['train_seasons'])}&ndash;{max(cfg['validation_seasons'])}. It never sees anything that describes the play itself (yards gained, pass length) or team and player identity; a unit test enforces this.</li>
<li><b>Optional extension:</b> <code>shotgun</code> and <code>no_huddle</code>. These show only as the offense lines up, so these models are reported separately and are not the headline.</li>
</ul>

<h3>Train / validation / test split</h3>
<p>The split is by <b>season, in time order</b>, never random: a random split would put plays from one game in both training and test sets and let the model peek at the future. The validation season chooses hyperparameters; the test seasons were used once, after the final models were fit.</p>
{split_table}
</section>

<section id="models">
<h2><span class="num">3</span>Models and why I chose them</h2>
{models_table}
<p><b>Why gradient boosting over logistic regression.</b> Play calling depends on interactions between score, clock and down. A linear model needs me to guess each interaction in advance; boosting finds them. The cost is interpretability, so I also report permutation importance. The results bear the choice out: boosting beats logistic regression by {pts(c['gbm_vs_logreg_accuracy']['diff'])} accuracy points (95% CI {ci_pts(c['gbm_vs_logreg_accuracy'])}).</p>
<p class="note"><b>Not tried:</b> random forests, neural networks and large language models. I expect a forest to match boosting and neural nets or LLMs to lose on 11 numeric columns, but that is an expectation, not a finding.</p>
{details("Hyperparameter tuning (validation season only)", tune_table + '<p class="note">Validation scores barely move across the settings tried, so the results do not hinge on a lucky choice.</p>')}
</section>

<section id="baselines">
<h2><span class="num">4</span>The non-AI approaches I compared against</h2>
<ol>
<li><b>Always predict the majority class (&ldquo;pass&rdquo;).</b> No information used; sets the floor.</li>
<li><b>Hand-written rule of thumb.</b> Pass if 7+ yards to go, or 3rd down with 4+ to go, or trailing with two minutes or less left in a half. Written from football sense before seeing results, never tuned.</li>
<li><b>Historical lookup table.</b> The pass rate in training seasons for each down, distance band and field zone: the scouting table a coach could keep.</li>
<li><b>Lookup table + game script.</b> The same table, also split by score margin and clock (last two minutes of a half, rest of the 4th quarter, everything else).</li>
</ol>
<div class="callout"><p><b>A disclosure.</b> I added #4 <i>after</i> seeing the first results, because the plain lookup ({pct(tm['lookup']['accuracy'])}) ignored score and clock and was an unfairly weak opponent: ML looked {pts(gain_basic['diff'])} points better. The bands were fixed in advance and not tuned on the test set, but it was a second look. It is why the headline edge is {pts(gain_script['diff'])} points rather than {pts(gain_basic['diff'])}.</p></div>
</section>

<section id="evaluation">
<h2><span class="num">5</span>Evaluation</h2>
<h3>Which measures, and why</h3>
<ul>
<li><b>Accuracy</b> is easy to read, but about {pct(sp['test']['pass_rate'], 0)} of plays are passes, so always guessing &ldquo;pass&rdquo; already scores {pct(tm['majority']['accuracy'])}. It is never read without that reference.</li>
<li><b>Balanced accuracy and macro-F1</b> weight runs and passes equally, so guessing the common class cannot inflate them. (F1 on the &ldquo;pass&rdquo; class alone barely separates the methods: {tm['majority']['f1_pass']:.3f} for always-pass vs. {tm['gbm_situation']['f1_pass']:.3f} for boosting, so I do not use it.)</li>
<li><b>Log loss and Brier score</b> judge the probabilities, not just the call: a defense cares whether a play is 55% or 95% likely to be a pass.</li>
<li><b>ROC-AUC and a calibration curve</b> check how well plays are ranked, and whether &ldquo;70% pass&rdquo; really means about 70%.</li>
<li><b>95% confidence intervals</b> come from resampling whole <i>games</i>, because plays within a game are not independent. Method-to-method comparisons are paired on the same plays.</li>
</ul>

<h3 id="calculation">How the results were calculated</h3>
<p><b>The short version.</b> Fit each model on past seasons. Have it call every play in seasons it never saw. Count how often it was right and how good its probabilities were. Repeat on random re-samples of games to get error bars. Compare with the non-AI baselines on exactly the same plays. The steps below use the actual numbers from this run.</p>
<details class="btn" id="calc-steps"><summary><span class="when-closed">Show the step-by-step calculation</span><span class="when-open">Hide the step-by-step calculation</span></summary>
<div class="dbody">{calc_steps}</div></details>
</section>

<section id="results">
<h2><span class="num">6</span>Results</h2>
<h3>Results on the held-out test seasons</h3>
{results_table}
<p class="note">Highlighted: the headline model. The rule of thumb gives yes/no calls only, so it has no probability-based scores.</p>
<figure><div class="figbox">{img("model_comparison.png", "Dot plot of test accuracy and log loss with 95% confidence intervals for all eight methods")}</div>
<figcaption>Test accuracy and log loss with 95% intervals. Grey: non-AI baselines. Orange: logistic regression. Blue: gradient boosting.</figcaption></figure>

<h3>Does the AI beat a reasonable non-AI approach?</h3>
<ul>
<li><b>Yes, modestly.</b> Boosting beats the game-script lookup by {pts(gain_script['diff'])} accuracy points and {abs(c['gbm_vs_lookup_script_logloss']['diff']):.3f} in log loss. Both intervals exclude zero, and it wins in each test season.</li>
<li><b>Most of the gain over a naive table is game situation, not ML.</b> Adding score and clock to the lookup recovered about {share_explained:.0%} of the gap to boosting.</li>
<li><b>Model choice matters.</b> Logistic regression ({pct(tm['logreg_situation']['accuracy'])}) is <i>worse</i> than the game-script table ({pct(tm['lookup_script']['accuracy'])}), plausibly because a linear model misses interactions (I did not test this). ML is not automatically better than a good table.</li>
<li><b>Formation helps a lot but arrives late.</b> Adding shotgun and no-huddle gives {pts(c['formation_gain_accuracy']['diff'])} points ({pct(tm['gbm_formation']['accuracy'])}), but that information is revealed as the offense lines up.</li>
</ul>
{details("All pairwise comparisons, with confidence intervals", cmp_table + '<p class="note">A positive accuracy difference or a negative log-loss difference means the first method is better.</p>')}
{details("Accuracy in each test season", seasons_table)}

<h3>Sanity checks and calibration</h3>
<ul>
<li><b>Label-shuffle control.</b> The same model trained on randomly shuffled labels scores {pct(sh['accuracy'])} accuracy (majority rate {pct(tm['majority']['accuracy'])}) and ROC-AUC {sh['roc_auc']:.2f}: chance. So the real model's skill is not a leak or an evaluation bug.</li>
<li><b>Calibration.</b> In each of ten probability bins, predicted and observed pass rates differ by at most {100 * cal_gap:.1f} points, so the probabilities can be taken at face value.</li>
<li><b>What it relies on.</b> Mainly {importance_note}, then the clocks. Home field, timeouts and quarter barely matter. That matches football intuition. (Permutation importance understates features that overlap, such as quarter and game clock.)</li>
</ul>
<div class="figpair">
<figure><div class="figbox">{img("calibration.png", "Calibration curve: predicted versus observed pass rate for gradient boosting and logistic regression")}</div>
<figcaption>Calibration: points near the diagonal mean the probabilities match reality.</figcaption></figure>
<figure><div class="figbox">{img("importance.png", "Bar chart of permutation importance for each input feature")}</div>
<figcaption>Permutation importance: how much log loss worsens when one input is shuffled.</figcaption></figure>
</div>
</section>

<section id="failures">
<h2><span class="num">7</span>Where it still fails</h2>
<figure><div class="figbox">{img("failure_slices.png", "Dumbbell chart of accuracy by game situation for the best non-AI baseline versus gradient boosting")}</div>
<figcaption>Accuracy by game situation on the test seasons. Grey: {base_label}. Blue: gradient boosting.</figcaption></figure>
<ul>
<li><b>Biggest wins:</b> {top[0]['slice'].lower()} ({pts(top[0]['gbm'] - top[0][base])} points) and {top[1]['slice'].lower()} ({pts(top[1]['gbm'] - top[1][base])}), where score and clock dictate the call.</li>
<li><b>Almost no gain:</b> {', '.join(f"{b['slice'].lower()} ({pts(b['gbm'] - b[base])})" for b in bottom)}. On 3rd and long about {pct(third_long['pass_rate'], 0)} of calls are passes already, so little is left to predict.</li>
<li><b>The weak spot that matters most is 1st and 10.</b> It is {share_first:.0%} of all test plays, offenses pass only {pct(first_down['pass_rate'], 0)} of the time, and the model is right just {pct(first_down['gbm'])} (baseline {pct(first_down[base])}). Offenses are deliberately unpredictable here, and the missing information (personnel, opponent, play-caller) matters most.</li>
<li><b>Overall ceiling.</b> Even with formation, accuracy is {pct(tm['gbm_formation']['accuracy'])}: about one play in four is still called wrong.</li>
</ul>
{details("Accuracy in every situation slice", slice_table_html)}
</section>

<section id="errors">
<h2><span class="num">8</span>How the code handles errors and unexpected inputs</h2>
<ul>
<li><b>Downloads:</b> retries with backoff and timeouts; every file is checked for completeness and gzip integrity before it is used, and a bad cached file is deleted and fetched again. A season that is not published yet (HTTP 404) is skipped with a warning.</li>
<li><b>Data:</b> a file missing a required column raises a clear <code>DataError</code>. Rows with missing inputs are dropped and counted. The pipeline refuses to run if a split is empty, has one class, is out of time order, or shares a game with another split.</li>
<li><b>Models:</b> lookup tables fall back to the overall pass rate for unseen situations; probabilities are clipped so log loss is never infinite; the one-hot encoder ignores unseen categories.</li>
<li><b>Single predictions (<code>predict.py</code>):</b> impossible input (fifth down, negative time, a clock that contradicts the quarter, more yards to go than yards to the end zone, text, NaN) gets a clear message and exit code 2.</li>
<li><b>Tests:</b> {count_tests()} automated tests (<code>python -m unittest discover -s tests</code>) cover cleaning, labels, corrupt and truncated downloads, split leakage, input validation, metrics, an end-to-end run on synthetic data with a planted signal, and repository checks (no secrets, README paths exist). They need no internet.</li>
</ul>
{details("Example output of predict.py", f"<pre><code>{demo}</code></pre>")}
</section>

<section id="limits">
<h2><span class="num">9</span>Limitations</h2>
<ul>
<li><b>The ceiling is in the data.</b> Personnel, the opposing defense, the quarterback, the play-caller's habits and the game plan are not in these columns, and they drive many calls, especially on 1st down.</li>
<li><b>One league-wide model.</b> A run-heavy team and a pass-heavy team get the same prediction for the same situation.</li>
<li><b>Accuracy is not decision value.</b> I measured how often the guess is right, not how much it would help a defense. A {pts(gain_script['diff'])}-point edge over a good table may not change a coach's decisions.</li>
<li><b>Choices that shape the results:</b> 4th downs and overtime excluded, scrambles counted as passes, a 0.5 threshold, the lookup-table bands. Other reasonable choices would move the numbers, probably not the ranking.</li>
<li><b>Two test seasons.</b> The test set is large ({num(sp['test']['n_plays'])} plays) but covers two years. Strategy drifts (passes were {pct(sp['train']['pass_rate'])} of training plays and {pct(sp['test']['pass_rate'])} of test plays), so a model trained on 2016&ndash;2023 slowly gets stale.</li>
<li><b>Process caveats.</b> One baseline was added after the first results (Section 4); no model or hyperparameter was changed after seeing test results. Boosting's early stopping holds out a random 10% of training plays, a mild time mix inside the training data only. nflverse occasionally corrects old games; the SHA-256 of each raw file used is stored in <code>results/results.json</code>.</li>
<li><b>Not a betting tool.</b> Nothing here is tested against betting markets.</li>
</ul>
</section>

<section id="conclusions">
<h2><span class="num">10</span>Conclusions</h2>
<ol>
<li>From the situation alone, ML calls the next play correctly about {pct(tm['gbm_situation']['accuracy'], 0)} of the time, and its probabilities are well calibrated.</li>
<li>That beats every non-AI approach I built, but the margin over a fair, game-aware lookup table is small ({pts(gain_script['diff'])} accuracy points). Much of the apparent ML advantage over naive baselines is just knowing the score and clock.</li>
<li>The practical value is better <i>probabilities</i> (log loss {tm['gbm_situation']['log_loss']:.3f} vs. {tm['lookup_script']['log_loss']:.3f}) and automatic discovery of interactions, not a dramatic jump in right/wrong calls. The model is weakest on 1st and 10, so improving it needs new information, not a fancier algorithm.</li>
</ol>
</section>

<section id="reproduce">
<h2><span class="num">11</span>Code, data and how to reproduce</h2>
<p>Everything behind this page is public: the source code, the evaluation data, the test cases and step-by-step instructions.</p>
<p style="margin-top:0">{repo_button}</p>
<table class="filemap">
<thead><tr><th scope="col">What</th><th scope="col">Where in the repository</th></tr></thead>
<tbody>
<tr><th scope="row">Instructions to reproduce</th><td>{gh("README.md", "blob")} (start here; also a one-page map in {gh("START_HERE_for_teaching_team.md", "blob")})</td></tr>
<tr><th scope="row">Source code</th><td>{gh("run_experiment.py", "blob")} (main program) and {gh("src/", "tree")} (data, models, metrics, figures); {gh("build_site.py", "blob")} builds this page</td></tr>
<tr><th scope="row">Evaluation data</th><td>{gh("data/processed/plays_cleaned.csv.gz", "blob")}: every cleaned play used, including the held-out 2024&ndash;2025 test seasons</td></tr>
<tr><th scope="row">Test cases</th><td>{gh("tests/", "tree")}: {tests_n} automated tests, no internet needed</td></tr>
<tr><th scope="row">Results behind every number</th><td>{gh("results/", "tree")}: <code>results.json</code>, <code>test_metrics.csv</code>, <code>slices.csv</code> and the figures</td></tr>
<tr><th scope="row">Raw data source</th><td><a href="https://github.com/nflverse/nflverse-data/releases/tag/pbp">nflverse play-by-play files</a>, downloaded automatically if you choose the from-scratch option</td></tr>
</tbody></table>
<h3>Reproduce in four commands</h3>
<pre><code>pip install -r requirements.txt
python run_experiment.py --use-processed   # offline, about 1 minute
python build_site.py                       # rebuilds this page
python -m unittest discover -s tests       # runs the test cases</code></pre>
<p class="note">Everything is seeded. Tested with Python {html.escape(v['python'])}, scikit-learn {html.escape(v['scikit_learn'])}, pandas {html.escape(v['pandas'])}, numpy {html.escape(v['numpy'])}. No API keys are used.</p>
</section>
"""

    foot = """
<footer><div class="wrap"><p>Data: nflverse / nflfastR (MIT license). Built with an AI coding agent (Claude) as part of the assignment; every number on this page is generated by the code in the repository.</p></div></footer>
"""
    return f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Predicting run vs. pass in the NFL</title>
<meta name="description" content="Can machine learning predict whether an NFL offense will run or pass? A test against non-AI baselines on {num(sp['test']['n_plays'])} unseen plays.">
<meta name="color-scheme" content="light dark">
<style>{CSS}</style></head><body>
<a class="skip" href="#problem">Skip to content</a>
{hero}<main class="wrap">{main}</main>{foot}
<script>{SCRIPT}</script>
</body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", type=Path, default=ROOT / "results" / "results.json")
    ap.add_argument("--out", type=Path, default=ROOT / "docs")
    ap.add_argument("--repo-url", default="", help="public GitHub URL to link from the page")
    args = ap.parse_args()
    if not args.results.exists():
        sys.exit(f"{args.results} not found. Run python run_experiment.py first.")
    r = json.loads(args.results.read_text())
    try:
        page = build(r, args.repo_url)
    except ValueError as err:  # bad --repo-url
        sys.exit(str(err))
    args.out.mkdir(parents=True, exist_ok=True)
    fig_out = args.out / "figures"
    fig_out.mkdir(exist_ok=True)
    for png in (args.results.parent / "figures").glob("*.png"):
        shutil.copy(png, fig_out / png.name)
    (args.out / "index.html").write_text(page, encoding="utf-8")
    # Serve the folder exactly as built: without this marker GitHub Pages runs Jekyll over it first,
    # which is an extra step that can fail the "pages build and deployment" run.
    (args.out / ".nojekyll").touch()
    print(f"Wrote {args.out / 'index.html'}")


if __name__ == "__main__":
    main()

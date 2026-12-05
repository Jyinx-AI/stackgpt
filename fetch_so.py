"""Fetch top-voted Stack Overflow questions (Python + JavaScript),
strip HTML, build a plain-text corpus for the tiny GPT.
Uses the public Stack Exchange API, no key, a few pages only.
"""
import json, re, html, time, urllib.request, urllib.parse

def fetch(tag, pages=3, pagesize=100):
    out = []
    for page in range(1, pages+1):
        q = urllib.parse.urlencode({
            "page": page, "pagesize": pagesize,
            "order": "desc", "sort": "votes",
            "tagged": tag, "site": "stackoverflow",
            "filter": "withbody",
        })
        url = f"https://api.stackexchange.com/2.3/questions?{q}"
        print(f"fetching {tag} page {page} ...", flush=True)
        req = urllib.request.Request(url, headers={"User-Agent": "tiny-gpt-experiment/1.0"})
        for attempt in range(5):
            try:
                with urllib.request.urlopen(req, timeout=30) as r:
                    data = json.load(r)
                break
            except Exception as e:
                print(f"  attempt {attempt+1} failed: {e}, waiting {10*(attempt+1)}s...")
                time.sleep(10*(attempt+1))
        else:
            print("  giving up on this page")
            continue
        out.extend(data.get("items", []))
        print(f"  got {len(data.get('items', []))} questions, quota_remaining={data.get('quota_remaining')}")
        # save incrementally so a later 429 doesn't lose everything
        with open("partial.json", "w") as f:
            json.dump(out, f)
        time.sleep(5)
    return out

def clean_body(body):
    # keep code blocks as plain text, strip other tags
    body = re.sub(r"<pre><code>(.*?)</code></pre>", r"\nCODE:\n\1\n", body, flags=re.S)
    body = re.sub(r"<code>(.*?)</code>", r" \1 ", body, flags=re.S)
    body = re.sub(r"<[^>]+>", " ", body)
    body = html.unescape(body)
    body = re.sub(r"[ \t]+", " ", body)
    body = re.sub(r"\n\s*\n+", "\n", body)
    return body.strip()

all_items = []
for tag in ["python", "javascript"]:
    all_items.extend(fetch(tag, pages=3))

print(f"total questions: {len(all_items)}")
texts = []
for it in all_items:
    title = it.get("title", "")
    body = clean_body(it.get("body", ""))
    texts.append(f"Q: {title}\n{body}\n\n")

corpus = "\n".join(texts)
# repeat a bit to get to a decent size if it's small, like the Shakespeare corpus was 1.1M
print(f"corpus chars: {len(corpus):,}, unique chars: {len(set(corpus))}")
with open("corpus.txt", "w", encoding="utf-8") as f:
    f.write(corpus)
print("saved corpus.txt")
print(corpus[:2000])

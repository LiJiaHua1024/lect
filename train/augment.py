"""Orthographic noise, short-crop, code-switch, and zxx/und procedural generators.

All generators are purely procedural / corpus-driven and strictly independent of
LectBench curated test items.
"""

from __future__ import annotations

import hashlib
import random
import re
import string
import unicodedata

_WS_RE = re.compile(r"\s+")

# ---------------------------------------------------------------------------
# 1. Orthographic Noise Augmentations (T5 Robustness)
# ---------------------------------------------------------------------------

_EXTRA_ASCII_FOLD = str.maketrans(
    {
        "đ": "d", "Đ": "D", "ł": "l", "Ł": "L", "ø": "o", "Ø": "O",
        "ß": "ss", "æ": "ae", "Æ": "AE", "œ": "oe", "Œ": "OE",
        "þ": "th", "ð": "d", "ı": "i", "İ": "I",
    }
)

_LEET_MAP: dict[str, tuple[str, ...]] = {
    "a": ("4", "@"), "A": ("4", "@"),
    "e": ("3",), "E": ("3",),
    "i": ("1", "!"), "I": ("1",),
    "o": ("0",), "O": ("0",),
    "s": ("5", "$"), "S": ("5", "$"),
    "t": ("7",), "T": ("7",),
}

# Latin <-> Cyrillic/Greek visual homoglyphs
_HOMOGLYPH_MAP: dict[str, str] = {
    "a": "а", "c": "с", "e": "е", "o": "о", "p": "р", "x": "х", "y": "у",
    "A": "А", "B": "В", "C": "С", "E": "Е", "H": "Н", "K": "К", "M": "М",
    "O": "О", "P": "Р", "T": "Т", "X": "Х",
    "а": "a", "с": "c", "е": "e", "о": "o", "р": "p", "х": "x", "у": "y",
}


def strip_diacritics(text: str) -> str:
    s = text.translate(_EXTRA_ASCII_FOLD)
    nfd = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")


def apply_leetspeak(text: str, rng: random.Random, prob: float = 0.55) -> str:
    out = []
    for ch in text:
        if ch in _LEET_MAP and rng.random() < prob:
            out.append(rng.choice(_LEET_MAP[ch]))
        else:
            out.append(ch)
    return "".join(out)


def apply_homoglyphs(text: str, rng: random.Random, prob: float = 0.45) -> str:
    out = []
    for ch in text:
        if ch in _HOMOGLYPH_MAP and rng.random() < prob:
            out.append(_HOMOGLYPH_MAP[ch])
        else:
            out.append(ch)
    return "".join(out)


def apply_antspeak(text: str, rng: random.Random) -> str:
    words = text.strip().split()
    if not words:
        return text
    u = rng.random()
    # Cover single-space-everywhere (50%), double-space (35%), and triple-space (15%) antspeak
    # so Stage-2 learns both word-separated and fully-joined collapsed byte sequences.
    sep = " " if u < 0.50 else ("  " if u < 0.85 else "   ")
    return sep.join(" ".join(list(w)) for w in words[:18])


def random_short_crop(text: str, rng: random.Random, min_chars: int = 3, max_chars: int = 22) -> str:
    """Create a realistic short snippet (1-22 chars) preserving word boundaries when possible."""
    s = text.strip()
    if len(s) <= max_chars:
        return s
    words = s.split()
    if len(words) >= 2:
        start = rng.randint(0, len(words) - 1)
        target = rng.randint(min_chars, max_chars)
        acc: list[str] = []
        total = 0
        for w in words[start:]:
            if total > 0 and total + 1 + len(w) > target:
                break
            acc.append(w)
            total += len(w) + (1 if total > 0 else 0)
            if total >= target:
                break
        res = " ".join(acc).strip()
        if len(res) >= min_chars:
            return res
    # Character-level crop (important for CJK/Thai/Japanese/Khmer)
    target = rng.randint(min_chars, min(max_chars, len(s)))
    start = rng.randint(0, max(0, len(s) - target))
    return s[start : start + target].strip()


def apply_orthography_aug(text: str, label: str, rng: random.Random) -> str | None:
    """Apply one random orthographic perturbation preserving the true language label."""
    script = label.split("_", 1)[1]
    r = rng.random()
    if script == "Latn":
        if r < 0.45:
            stripped = strip_diacritics(text)
            return stripped if stripped != text else apply_leetspeak(text, rng)
        if r < 0.68:
            return apply_leetspeak(text, rng, prob=rng.uniform(0.35, 0.75))
        if r < 0.86:
            return apply_homoglyphs(text, rng, prob=rng.uniform(0.25, 0.65))
        return apply_antspeak(text, rng)
    if script == "Cyrl":
        if r < 0.60:
            return apply_homoglyphs(text, rng, prob=rng.uniform(0.25, 0.65))
        return apply_antspeak(text, rng)
    # Non-Latin scripts: antspeak or random whitespace perturbation
    if r < 0.50:
        return apply_antspeak(text, rng)
    return None


def inject_loanword_mix(matrix_text: str, foreign_pool: list[str], rng: random.Random) -> str:
    """Inject 1-2 short tokens from another language into matrix_text, keeping matrix label."""
    words = matrix_text.split()
    if len(words) < 3 or not foreign_pool:
        return matrix_text
    foreign_toks = [t for t in rng.choice(foreign_pool).split() if 2 <= len(t) <= 14]
    if not foreign_toks:
        return matrix_text
    span_len = 1 if rng.random() < 0.78 else min(2, len(foreign_toks))
    start = rng.randint(0, max(0, len(foreign_toks) - span_len))
    insert_span = " ".join(foreign_toks[start : start + span_len])
    pos = rng.randint(1, len(words)) if len(words) <= 4 else rng.randint(1, len(words) - 1)
    out = words[:pos] + [insert_span] + words[pos:]
    return " ".join(out)


def mix_code_switch(primary_text: str, secondary_text: str, rng: random.Random) -> str:
    """Blend 65-80% tokens of primary language with 20-35% tokens of secondary language.

    Builds realistic Hinglish (`hin_Latn` + `eng_Latn`) and Spanglish (`spa_Latn` + `eng_Latn`)
    code-switched utterances strictly from source-disjoint training pools.
    """
    p_words = primary_text.split()
    s_words = secondary_text.split()
    if len(p_words) < 3 or len(s_words) < 2:
        return primary_text
    p_take = p_words[: rng.randint(3, min(14, len(p_words)))]
    n_ins = max(1, min(len(s_words), int(len(p_take) * rng.uniform(0.22, 0.42))))
    s_start = rng.randint(0, max(0, len(s_words) - n_ins))
    s_chunk = s_words[s_start : s_start + n_ins]

    if rng.random() < 0.55:
        # Clause-level switch: primary + secondary or secondary + primary
        if rng.random() < 0.65:
            return " ".join(p_take + s_chunk)
        return " ".join(s_chunk + p_take)
    # Intra-sentential token insertion
    out = list(p_take)
    for tok in s_chunk:
        out.insert(rng.randint(0, len(out)), tok)
    return " ".join(out)


# ---------------------------------------------------------------------------
# 2. Procedural `zxx_Zxxx` (Non-Language / Code / Logs / Structured Noise)
# ---------------------------------------------------------------------------

_VARS = (
    "idx", "buf", "cfg", "ctx", "req", "res", "val", "cnt", "ptr", "node",
    "items", "cache", "state", "token", "batch", "score", "delta", "limit",
    "offset", "payload", "handler", "session", "worker", "metric", "result",
)
_FUNCS = (
    "parse", "encode", "decode", "fetch", "build", "render", "update", "merge",
    "filter", "resolve", "compute", "validate", "dispatch", "serialize", "flush",
)
_DOMAINS = (
    "api.example.org", "cdn.service.net", "metrics.internal.io", "auth.cloud.dev",
    "storage.node.local", "docs.runtime.app", "proxy.edge.systems", "git.repo.org",
)
_PATHS = ("v1/users", "v2/models", "api/health", "assets/bundle.js", "etc/nginx", "var/log", "usr/bin", "opt/app")
_COMMENTS_MULTI = (
    "// retry on timeout",
    "# normalize input buffer",
    "// 初始化连接池",
    "# 处理缓存超时重试",
    "// バッファをフラッシュする",
    "# 入力データを検証",
    "// проверка статуса",
    "# валидация конфигурации",
    "// Konfiguration prüfen",
    "# manejar error de red",
    "// vérifier le jeton",
)
_EMOJIS = "😀😂🔥🚀✅❌⚠️💡🎉✨👍❤️🤖📦🔧🐛📊🔍🌐💻🎯⭐🔥💯🙌"


_TLDS = (
    "com", "org", "net", "io", "dev", "app", "gov", "edu", "info", "biz",
    "es", "de", "fr", "it", "cz", "pl", "nl", "uk", "ru", "cn", "jp", "kr",
    "br", "mx", "ar", "ch", "at", "be", "se", "no", "fi", "dk", "pt", "tr",
    "co.uk", "com.br", "co.jp", "sh.cn", "net.cn", "com.cn", "org.uk",
)
_MAIL_PROVIDERS = (
    "gmail.com", "yahoo.com", "hotmail.com", "outlook.com", "icloud.com",
    "seznam.cz", "post.cz", "web.de", "gmx.de", "orange.fr", "free.fr",
    "libero.it", "mail.ru", "yandex.ru", "qq.com", "163.com", "naver.com",
    "wp.pl", "o2.pl", "uol.com.br", "proton.me", "live.com",
)


def generate_zxx_sample(rng: random.Random, word_pool: list[str] | None = None) -> str:
    """Procedurally generate diverse non-linguistic / code / structured noise / domain / email / plate samples."""
    kind = rng.choices(
        [
            "code_py", "code_js_rs", "sql_cli", "json_yaml", "url_path",
            "log_trace", "numbers_id", "symbols_mash", "gibberish", "sku_regex_latex",
            "bare_domain", "bare_email", "plate_date_code",
        ],
        weights=[0.10, 0.10, 0.08, 0.07, 0.07, 0.07, 0.06, 0.05, 0.10, 0.06, 0.09, 0.08, 0.07],
    )[0]
    v1, v2, v3 = rng.sample(_VARS, 3)
    fn = rng.choice(_FUNCS)
    n1, n2 = rng.randint(1, 512), rng.randint(1, 9999)

    def _pick_latin_word() -> str:
        if word_pool:
            for _ in range(5):
                w = rng.choice(word_pool)
                w_clean = re.sub(r"[^a-zA-Z]", "", w).lower()
                if 3 <= len(w_clean) <= 14:
                    return w_clean
        return rng.choice(_VARS + _FUNCS)

    if kind == "bare_domain":
        w1 = _pick_latin_word()
        w2 = _pick_latin_word()
        tld = rng.choice(_TLDS)
        sub = rng.random()
        if sub < 0.35:
            return f"{w1}.{tld}"
        if sub < 0.70:
            return f"{w1}.{w2}.{tld}"
        if sub < 0.85:
            return f"www.{w1}-{w2}.{tld}"
        return f"http://{w1}.{tld}/" if rng.random() < 0.5 else f"{w1}{w2}.{tld}"

    if kind == "bare_email":
        w1 = _pick_latin_word()
        w2 = _pick_latin_word()
        prov = rng.choice(_MAIL_PROVIDERS) if rng.random() < 0.75 else f"{_pick_latin_word()}.{rng.choice(_TLDS)}"
        sub = rng.random()
        if sub < 0.35:
            return f"{w1}{rng.randint(1, 99)}@{prov}"
        if sub < 0.70:
            sep = rng.choice((".", "_", "", "-"))
            return f"{w1}{sep}{w2}@{prov}"
        return f"{w1[0]}{w2}{rng.choice(('', str(rng.randint(1, 99))))}@{prov}"

    if kind == "plate_date_code":
        sub = rng.random()
        if sub < 0.35:
            # License plate / short alnum ID: e.g. `4YR 531`, `ZKU 6535`, `7521 YNY`, `AB-123-CD`
            l2 = "".join(rng.choices(string.ascii_uppercase, k=rng.randint(2, 3)))
            d3 = "".join(rng.choices(string.digits, k=rng.randint(3, 4)))
            p_mode = rng.random()
            if p_mode < 0.35:
                return f"{l2} {d3}"
            if p_mode < 0.65:
                return f"{d3} {l2}"
            if p_mode < 0.85:
                return f"{rng.randint(1, 9)}{l2[:2]} {d3[:3]}"
            return f"{l2[:2]}-{d3[:3]}-{''.join(rng.choices(string.ascii_uppercase, k=2))}"
        if sub < 0.65:
            # Bare date / time / phone / dimension
            sep = rng.choice(("-", "/", "."))
            d, mo, yr = rng.randint(1, 28), rng.randint(1, 12), rng.randint(1985, 2029)
            return rng.choice(
                [
                    f"{d:02d}{sep}{mo:02d}{sep}{yr}",
                    f"{yr}{sep}{mo:02d}{sep}{d:02d}",
                    f"+{rng.randint(1, 99)}{rng.randint(100000000, 999999999)}",
                    f"{rng.choice((640, 1280, 1920, 2560, 3840))}x{rng.choice((480, 720, 1080, 1440, 2160))}",
                    f"{rng.randint(0, 23):02d}:{rng.randint(0, 59):02d}:{rng.randint(0, 59):02d}",
                ]
            )
        # Social handle / hex color / CLI one-liner
        h6 = hashlib.md5(f"c-{n1}-{n2}".encode()).hexdigest()[:6]
        return rng.choice(
            [
                f"#{h6.upper()}",
                f"@{_pick_latin_word()}_{n1}",
                f"git rebase -i HEAD~{n1 % 8 + 1} && cargo test --release",
                f"npm run build -- --mode={v1} --port={n2 % 9000 + 1000}",
                f"kubectl get pods -n {v1}-{n1 % 9} -o wide",
            ]
        )

    if kind == "code_py":
        cmt = (rng.choice(_COMMENTS_MULTI) + "\n") if rng.random() < 0.35 else ""
        templates = [
            f"{cmt}def {fn}_{v1}({v2}: list[int], {v3}: int = {n1}) -> float:\n    return sum(x for x in {v2} if x > {v3}) / max(len({v2}), 1)",
            f"if {v1} is not None and {v2}.get('{v3}', 0) >= {n1}:\n    {v2}['{v3}'] += 1",
            f"for i, {v1} in enumerate({v2}[:{n1}]):\n    {v3}[i] = ({v1} << 2) ^ 0x{n2:04x}",
            f"import os, sys, json\n{v1} = [k for k, v in {v2}.items() if v != {n1}]",
            f"@dataclass(frozen=True)\nclass {fn.capitalize()}Config:\n    {v1}: str = '{v2}'\n    {v3}: int = {n1}",
        ]
        return rng.choice(templates)

    if kind == "code_js_rs":
        cmt = (rng.choice(_COMMENTS_MULTI) + "\n") if rng.random() < 0.35 else ""
        templates = [
            f"{cmt}const {v1} = await fetch('/{_PATHS[n1 % len(_PATHS)]}?id={n2}').then(r => r.json());",
            f"export function {fn}({v1}: Record<string, number>): number {{ return ({v1}.{v2} ?? 0) * {n1}; }}",
            f"{cmt}pub fn {fn}_{v1}({v2}: &[u8]) -> Result<usize, Error> {{ Ok({v2}.len().saturating_sub({n1})) }}",
            f"for (size_t i = 0; i < {v1}->len; ++i) {{ {v2}[i] ^= ({v3} + {n1}); }}",
            f"SELECT /* {v1} */ {v2}, COUNT(*) FROM tbl_{v3} WHERE status = {n1} GROUP BY {v2};",
            f"<div class=\"panel-{v1}\" data-id=\"{n2}\"><span id=\"{v2}\">{{{v3}}}</span></div>",
        ]
        return rng.choice(templates)

    if kind == "sql_cli":
        templates = [
            f"SELECT u.id, u.{v1}, COUNT(o.id) FROM {v2} u JOIN {v3} o ON u.id = o.uid WHERE o.ts > {n2} LIMIT {n1};",
            f"curl -sSL -H 'Authorization: Bearer tok_{n2}' https://{rng.choice(_DOMAINS)}/{rng.choice(_PATHS)}",
            f"docker run --rm -p {n1}:8080 -e MODE={v1} -v /data:/app/{v2} img:{n1 % 9}.{n2 % 20}",
            f"git rebase --onto origin/main HEAD~{n1 % 8 + 1} && cargo test --release -- --nocapture",
            f"ffmpeg -i input_{n1}.mp4 -c:v libx264 -crf {n1 % 10 + 18} -preset fast out_{n2}.mkv",
            f"chmod 0755 /{rng.choice(_PATHS)}/{v1}.sh && ./{v1}.sh --workers={n1 % 16 + 1}",
        ]
        return rng.choice(templates)

    if kind == "json_yaml":
        templates = [
            f'{{"id": {n2}, "{v1}": "{v2}_{n1}", "ok": true, "tags": ["{v3}", "v{n1 % 5}"], "latency_ms": {n1}.{n2 % 99}}}',
            f'{v1}:\n  host: 10.{n1 % 255}.{n2 % 255}.{n1 % 200 + 1}\n  port: {n2 % 60000 + 1024}\n  retries: {n1 % 5}',
            f"{v1}={n1}&{v2}={v3}_{n2}&format=json&v={n1 % 4}",
            f"id,{v1},{v2},{v3}\n{n1},0.{n2 % 999:03d},true,{n2}\n{n1+1},0.{(n2*7) % 999:03d},false,{n2+3}",
        ]
        return rng.choice(templates)

    if kind == "url_path":
        h = hashlib.sha256(f"{n1}:{n2}:{v1}".encode()).hexdigest()
        templates = [
            f"https://{rng.choice(_DOMAINS)}/{rng.choice(_PATHS)}/{v1}?q={v2}&ref={h[:10]}",
            f"C:\\Users\\admin\\AppData\\Local\\{v1}\\{v2}_{n1}\\bin\\{v3}.exe",
            f"/var/lib/{v1}/shards/{n1:04d}/{h[:16]}.jsonl.zst",
            f"mailto:{v1}.{v2}{n1}@{rng.choice(_DOMAINS)}",
            f"s3://bucket-{v1}-{n1}/{v2}/{h[:12]}.parquet",
        ]
        return rng.choice(templates)

    if kind == "log_trace":
        lvl = rng.choice(("INFO", "WARN", "ERROR", "DEBUG", "TRACE"))
        h = hashlib.md5(f"{n2}:{v1}".encode()).hexdigest()[:12]
        templates = [
            f"2026-{(n1 % 12) + 1:02d}-{(n2 % 28) + 1:02d}T{n1 % 24:02d}:{n2 % 60:02d}:{n1 % 60:02d}Z [{lvl}] {v1}.{fn} req={h} status={rng.choice((200, 201, 400, 404, 500, 503))} dt={n1 % 500}ms",
            f"Traceback (most recent call last):\n  File \"{v1}/{v2}.py\", line {n1}, in {fn}\nKeyError: '{v3}_{n2}'",
            f"GET /{rng.choice(_PATHS)} HTTP/1.1 200 {n2} 192.168.{n1 % 255}.{n2 % 255}",
            f"[pid {n2}] segfault at 00007f{h[:10]} ip 000055{h[2:12]} error {n1 % 16}",
        ]
        return rng.choice(templates)

    if kind == "numbers_id":
        h = hashlib.sha256(f"{n1}-{n2}-{v2}".encode()).hexdigest()
        templates = [
            f"{h[:8]}-{h[8:12]}-4{h[13:16]}-a{h[17:20]}-{h[20:32]}",
            f"sha256:{h[:rng.choice((32, 48, 64))]}",
            f"{rng.randint(1,254)}.{rng.randint(0,255)}.{rng.randint(0,255)}.{rng.randint(1,254)}:{rng.randint(80,65535)}",
            f"+{rng.randint(1,99)}-{rng.randint(100,999)}-{rng.randint(100,999)}-{rng.randint(1000,9999)}",
            f"${rng.randint(1,9999)}.{rng.randint(0,99):02d} / €{rng.randint(1,9999)},{rng.randint(0,99):02d}",
            f"2026-{(n1%12)+1:02d}-{(n2%28)+1:02d} {(n1%24):02d}:{(n2%60):02d}:{(n1*3%60):02d}",
            f"f(x) = {n1%9+1}x^2 + {n2%9+1}x - {n1%7+1} = 0",
            " ".join(str(rng.randint(0, 99999)) for _ in range(rng.randint(2, 8))),
        ]
        return rng.choice(templates)

    if kind == "gibberish":
        # Crucial for CHALIS non-language robustness: random letter runs, consonant clusters,
        # pronounceable nonsense syllables, and mixed-case random token sequences
        g_sub = rng.random()
        if g_sub < 0.30:
            # Pure random lowercase/mixed ASCII gibberish words
            n_w = rng.randint(1, 8)
            alpha = string.ascii_lowercase if rng.random() < 0.6 else string.ascii_letters
            return " ".join("".join(rng.choices(alpha, k=rng.randint(3, 12))) for _ in range(n_w))
        if g_sub < 0.55:
            # Consonant-heavy / low-vowel keyboard mash
            cons = "bcdfghjklmnpqrstvwxz"
            n_w = rng.randint(1, 6)
            return " ".join("".join(rng.choices(cons, k=rng.randint(4, 11))) for _ in range(n_w))
        if g_sub < 0.80:
            # Random pronounceable pseudo-words (high-entropy CV/CVC nonsense that fools bag-of-ngrams)
            c_pool = "bcdfghjklmnpqrstvwxz"
            v_pool = "aeiou"
            words_g = []
            for _ in range(rng.randint(2, 9)):
                syls = []
                for _ in range(rng.randint(2, 5)):
                    syls.append(rng.choice(c_pool) + rng.choice(v_pool) + (rng.choice(c_pool) if rng.random() < 0.35 else ""))
                words_g.append("".join(syls))
            return " ".join(words_g)
        # Random Unicode Latin/punctuation/digit soup
        soup = string.ascii_letters + string.digits + "_-./:@#~*?!"
        return " ".join("".join(rng.choices(soup, k=rng.randint(4, 14))) for _ in range(rng.randint(1, 5)))

    if kind == "sku_regex_latex":
        h = hashlib.sha256(f"sku-{n1}-{n2}-{v1}".encode()).hexdigest()
        sku_p = "".join(rng.choices(string.ascii_uppercase, k=rng.randint(2, 4)))
        templates = [
            f"{sku_p}-{n1:04d}-{h[:4].upper()}-REV{n2 % 9}",
            f"^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{{{n1 % 4 + 2},}}$",
            f"\\frac{{{n1}x^2 + {n2 % 99}y}}{{\\sqrt{{\\alpha^2 + \\beta^2}}}} = \\sum_{{i=1}}^{{{n1 % 20 + 2}}} a_i",
            f"0x{h[:8]} 0x{h[8:16]} 0x{h[16:24]} 0x{h[24:32]}",
            f"fe80::{h[:4]}:{h[4:8]}:{h[8:12]}:{h[12:16]}/64",
            f"{rng.uniform(-90, 90):.5f}, {rng.uniform(-180, 180):.5f} ({n1}m ASL)",
            f"v{n1 % 12}.{n2 % 40}.{n1 % 15}-rc.{n2 % 7}+build.{h[:7]}",
            f"| col_{v1} | col_{v2} | col_{v3} |\n| --- | ---: | :---: |\n| {n1} | {n2} | {h[:6]} |",
        ]
        return rng.choice(templates)

    # symbols_mash
    sub = rng.random()
    if sub < 0.30:
        return "".join(rng.choices(_EMOJIS, k=rng.randint(2, 12)))
    if sub < 0.55:
        rows = ("qwertyuiop", "asdfghjkl", "zxcvbnm", "1234567890")
        row = rng.choice(rows)
        return "".join(rng.choices(row, k=rng.randint(5, 22)))
    if sub < 0.80:
        alphabet = string.ascii_letters + string.digits + "+/="
        return "".join(rng.choices(alphabet, k=rng.randint(12, 48)))
    punct = "!@#$%^&*()-_=+[]{}|;:,.<>?/\\"
    return "".join(rng.choices(punct + " ", k=rng.randint(4, 24))).strip() or "???"


# ---------------------------------------------------------------------------
# 3. Procedural `und_Zyyy` (Truly Ambiguous Ultra-Short Strings)
# ---------------------------------------------------------------------------

_UND_SHORT_POOL: tuple[str, ...] = (
    "ok", "OK", "no", "NO", "hi", "ha", "haha", "hahaha", "lol", "omg", "wtf",
    "hmm", "hm", "uh", "um", "oh", "ah", "eh", "yo", "hey", "bye", "thx", "ty",
    "np", "gg", "wp", "afk", "brb", "idk", "imo", "tbh", "fyi", "asap", "rip",
    "sos", "vip", "diy", "faq", "pdf", "jpg", "png", "mp3", "mp4", "cpu", "gpu",
    "ram", "ssd", "usb", "wifi", "html", "http", "json", "yaml", "sql", "api",
    "sdk", "cli", "gui", "ide", "os", "ui", "ux", "ai", "ml", "llm", "nlp",
    "kg", "km", "cm", "mm", "ml", "gb", "mb", "kb", "tb", "hz", "ghz", "ms",
    "am", "pm", "vs", "etc", "max", "min", "avg", "std", "var", "id", "ip",
    "x", "y", "z", "a", "b", "c", "n", "k", "m", "p", "q", "v1", "v2", "v3",
    "A+", "B-", "C#", "F1", "4K", "8K", "5G", "3D", "2D", "HD", "TV", "PC",
    "DNA", "RNA", "GPS", "ATM", "PIN", "SIM", "SMS", "VPN", "DNS", "SSH", "TLS",
    "ISO", "UTF", "ASCII", "NASA", "NATO", "FIFA", "UEFA", "NBA", "NFL", "UFC",
    "BMW", "IBM", "AMD", "ARM", "AWS", "GCP", "MIT", "BBC", "CNN", "NHK",
    "...", "???", "!!!", "---", "++", "==", "-> ", "=>", ":(", ":)", ":-)", "XD", "T_T", "^_^",
)


def generate_und_sample(rng: random.Random) -> str:
    r = rng.random()
    if r < 0.65:
        tok = rng.choice(_UND_SHORT_POOL)
        if rng.random() < 0.35:
            tok = tok.lower()
        elif rng.random() < 0.25:
            tok = tok.upper()
        if rng.random() < 0.25:
            tok += rng.choice(("!", "?", "...", "!!"))
        return tok
    if r < 0.85:
        # 1-2 random ASCII letters or initials
        n = rng.choice((1, 2))
        letters = "".join(rng.choices(string.ascii_letters, k=n))
        return letters if rng.random() < 0.5 else ".".join(letters.upper()) + "."
    # Two-token short universal combo
    return f"{rng.choice(_UND_SHORT_POOL)} {rng.choice(('1', '2', '3', '!', '?', 'ok', 'x'))}"

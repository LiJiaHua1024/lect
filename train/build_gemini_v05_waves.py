"""Build all 6 local-disk Gemini Work v0.5.0 Waves (65 shards, 260,150 rows, 150 hidden canaries).

Directly writes each wave to `E:/lect/train/data/gemini_v05/wave{1..6}/`:
  - `in/`: input audit shards / spec JSON / valid_labels.json / prior dedup hash lists
  - `out/`: target directory where Gemini Work writes JSONL outputs directly
  - `verify.py`: standalone closed-loop validator (exit code 0 == wave complete)

Private canary answers & raw crawl labels are isolated strictly outside the Gemini workspace at:
  `E:/lect/train/data/gemini_v05_private/wave1_private_manifest.json`

Usage:
    uv run --group bench python -m train.build_gemini_v05_waves
"""

from __future__ import annotations

import argparse
import hashlib
import io
import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import zstandard as zstd

from bench.decontam import DecontamIndex
from lect import Detector
from train.data_pipeline import BENCH_DECONTAM_PATH
from train.script_guard import V1_LABELS_ORDERED

TRAIN_V5_PATH = Path(__file__).resolve().parent / "data" / "scale_v5" / "train.jsonl.zst"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "lect_v04.lect"
DEFAULT_WORK_ROOT = Path(__file__).resolve().parent / "data" / "gemini_v05"
DEFAULT_PRIVATE_ROOT = Path(__file__).resolve().parent / "data" / "gemini_v05_private"

PRIOR_AUDIT_MANIFESTS = (
    Path(__file__).resolve().parent / "data" / "gemini_pack_v02" / "PACKET_MANIFEST_PRIVATE.json",
    Path(__file__).resolve().parent / "data" / "gemini_pack_v04" / "PACKET_MANIFEST_V04_PRIVATE.json",
)
PRIOR_LEX_V04_PATH = Path(__file__).resolve().parent / "data" / "gemini_v04_clean" / "task_a_lexicon.jsonl.zst"
PRIOR_ROM_PATHS = (
    Path(__file__).resolve().parent / "data" / "gemini_v02_clean" / "task_b_romanized.jsonl.zst",
    Path(__file__).resolve().parent / "data" / "gemini_v03_clean" / "target_a_romanized.jsonl.zst",
    Path(__file__).resolve().parent / "data" / "gemini_v04_clean" / "task_b_gaps.jsonl.zst",
)

CRAWL_SRCS = frozenset({"hplt2", "opus100", "fineweb2", "wiki", "madlad", "culturax", "cc100"})


def _h64(s: str) -> str:
    return hashlib.blake2b(s.strip().casefold().encode("utf-8"), digest_size=8).hexdigest()


def _load_zst_texts(paths: tuple[Path, ...]) -> list[str]:
    hashes: set[str] = set()
    dctx = zstd.ZstdDecompressor()
    for p in paths:
        if not p.exists():
            continue
        with p.open("rb") as fh, dctx.stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = str(obj.get("text", "")).strip()
                if txt:
                    hashes.add(_h64(txt))
    return sorted(hashes)


# ===========================================================================
# WAVE 1: 50-Language Full High-Conflict Crawl Audit (15 shards x 4,010 = 60,150)
# ===========================================================================
WAVE1_CLUSTERS: list[dict[str, Any]] = [
    {
        "shards": ["aud_00", "aud_01", "aud_02"],
        "candidates": ["hrv_Latn", "srp_Latn", "bos_Latn", "slv_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"hrv_Latn": 4000, "srp_Latn": 4000, "bos_Latn": 3000, "slv_Latn": 1000},
    },
    {
        "shards": ["aud_03", "aud_04"],
        "candidates": ["nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "nld_Latn", "afr_Latn", "deu_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"nob_Latn": 2000, "nno_Latn": 1600, "dan_Latn": 2000, "swe_Latn": 600, "nld_Latn": 900, "afr_Latn": 900},
    },
    {
        "shards": ["aud_05", "aud_06"],
        "candidates": ["msa_Latn", "ind_Latn", "jav_Latn", "tgl_Latn", "ceb_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"msa_Latn": 2000, "ind_Latn": 2000, "jav_Latn": 1200, "tgl_Latn": 1400, "ceb_Latn": 1400},
    },
    {
        "shards": ["aud_07"],
        "candidates": ["zul_Latn", "xho_Latn", "sot_Latn", "tsn_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"zul_Latn": 1200, "xho_Latn": 1200, "sot_Latn": 800, "tsn_Latn": 800},
    },
    {
        "shards": ["aud_08"],
        "candidates": ["ces_Latn", "slk_Latn", "pol_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"ces_Latn": 1600, "slk_Latn": 1600, "pol_Latn": 800},
    },
    {
        "shards": ["aud_09", "aud_10"],
        "candidates": ["mkd_Cyrl", "srp_Cyrl", "bul_Cyrl", "ukr_Cyrl", "bel_Cyrl", "rus_Cyrl", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"mkd_Cyrl": 1800, "srp_Cyrl": 1800, "bul_Cyrl": 1400, "ukr_Cyrl": 1400, "bel_Cyrl": 1000, "rus_Cyrl": 600},
    },
    {
        "shards": ["aud_11"],
        "candidates": ["lat_Latn", "cym_Latn", "gle_Latn", "ita_Latn", "fra_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"lat_Latn": 2000, "cym_Latn": 1200, "gle_Latn": 800},
    },
    {
        "shards": ["aud_12"],
        "candidates": ["glg_Latn", "cat_Latn", "por_Latn", "spa_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"glg_Latn": 1000, "cat_Latn": 1000, "por_Latn": 1000, "spa_Latn": 1000},
    },
    {
        "shards": ["aud_13"],
        "candidates": ["asm_Beng", "ben_Beng", "mar_Deva", "nep_Deva", "hin_Deva", "eng_Latn", "und_Zyyy", "zxx_Zxxx"],
        "quotas": {"asm_Beng": 1000, "ben_Beng": 600, "mar_Deva": 1000, "nep_Deva": 800, "hin_Deva": 600},
    },
    {
        "shards": ["aud_14"],
        "candidates": [
            "ara_Arab", "fas_Arab", "urd_Arab", "kur_Arab",
            "aze_Latn", "tur_Latn", "uzb_Latn",
            "zho_Hans", "zho_Hant", "yue_Hant",
            "eng_Latn", "und_Zyyy", "zxx_Zxxx",
        ],
        "quotas": {
            "ara_Arab": 600, "fas_Arab": 700, "urd_Arab": 600, "kur_Arab": 500,
            "aze_Latn": 500, "tur_Latn": 300, "uzb_Latn": 300,
            "zho_Hans": 150, "zho_Hant": 150, "yue_Hant": 200,
        },
    },
]

# Unambiguous canary bank per cluster family (10 unique canaries injected into every shard = 150 total)
CANARY_BANKS: dict[str, list[tuple[str, str]]] = {
    "bcms": [
        ("Trebam kupiti svježi kruh i mlijeko prije nego vlak krene iz Zagreba.", "hrv_Latn"),
        ("Općina je objavila raspored za idući tjedan i tisuću novih mjesta.", "hrv_Latn"),
        ("Večeras idemo u kazalište u Splitu, hvala lijepa na pozivu.", "hrv_Latn"),
        ("Treba da kupim hleb i mleko pre nego što voz krene iz Beograda.", "srp_Latn"),
        ("Gde si brate, čekam te ispred pozorišta već pola sata.", "srp_Latn"),
        ("Juče smo platili hiljadu dinara za ulaznice u Novom Sadu.", "srp_Latn"),
        ("Hajde na kahvu u mahalu, komšija me čeka kod avlije na čaršiji.", "bos_Latn"),
        ("Lahko ćemo završiti ove sedmice, jarane, svrati na ćevape u Sarajevo.", "bos_Latn"),
        ("Jaz sem včeraj šel v Ljubljano, jutri pa grem spet domov v hišo.", "slv_Latn"),
        ("Zakaj danes ni nikogar tukaj? Povej mi prosim kaj se dogaja.", "slv_Latn"),
        ("Oprosti, ne mogu doći u petak jer imam pregled u bolnici u Osijeku.", "hrv_Latn"),
        ("Sutra ujutru moram da predam dokumenta u opštini u Nišu.", "srp_Latn"),
        ("Merhaba komšija, bujrum u avliju da popijemo toplu kahvu.", "bos_Latn"),
        ("Please accept cookies to continue reading this article on our website.", "eng_Latn"),
        ("SELECT id, email FROM users WHERE active = true ORDER BY id DESC;", "zxx_Zxxx"),
        ("HTTP/1.1 502 Bad Gateway - upstream connection reset after 15000ms", "zxx_Zxxx"),
        ("Sign in with your account to view comments and save bookmarks.", "eng_Latn"),
        ("Vreme u Beogradu je danas lepo, vidimo se uveče kod železničke stanice.", "srp_Latn"),
        ("Vrijeme u Rijeci je danas lijepo, vidimo se navečer kod željezničkog kolodvora.", "hrv_Latn"),
        ("Mi gremo jutri na izlet v Maribor, vreme bo zelo sončno.", "slv_Latn"),
        ("Naredne sedmice putujemo iz Tuzle u Mostar sa familijom.", "bos_Latn"),
        ("U listopadu ćemo posjetiti knjižnicu i muzej u Dubrovniku.", "hrv_Latn"),
        ("U oktobru ćemo posetiti biblioteku i muzej u Kragujevcu.", "srp_Latn"),
        ("Naša obitelj živi u blizini sveučilišta već dvadeset godina.", "hrv_Latn"),
        ("Naša porodica živi u blizini univerziteta već dvadeset godina.", "srp_Latn"),
        ("Boli me glava od jučer, moram kupiti lijek u ljekarni.", "hrv_Latn"),
        ("Boli me glava od juče, moram da kupim lek u apoteci.", "srp_Latn"),
        ("Hvala vam puno za večeru, sve je bilo zaista ukusno, bujrum opet.", "bos_Latn"),
        ("Kje si kupil ta lepi plašč? Včeraj sem ga iskal po vseh trgovinah.", "slv_Latn"),
        ("git checkout -b release/v0.5.0 && cargo test --workspace", "zxx_Zxxx"),
    ],
    "nordic": [
        ("Jeg skal kjøpe nye sko i Oslo i morgen, det blir veldig hyggelig.", "nob_Latn"),
        ("Vi må snakke om hva som skjer neste uke på jobben i Bergen.", "nob_Latn"),
        ("Eg veit ikkje kvifor det tek so mykje tid å koma heim i dag.", "nno_Latn"),
        ("Ho sa at dei ikkje kunne gjera noko meir før måndag morgon.", "nno_Latn"),
        ("Jeg skal købe nye sko i København i morgen, det er rigtig godt.", "dan_Latn"),
        ("Hvad synes du om den nye aftale i denne uge? Det lyder meget fornuftigt.", "dan_Latn"),
        ("Jag ska åka tåg till Stockholm imorgon och träffa mina vänner.", "swe_Latn"),
        ("Ik ga morgen met de trein naar het kantoor in Utrecht.", "nld_Latn"),
        ("Ek het nie geweet dat ons môre so baie werk by die huis het nie.", "afr_Latn"),
        ("HTTP/1.1 504 Gateway Timeout - upstream failed after 30000ms", "zxx_Zxxx"),
        ("Hvor mye koster billetten til Trondheim denne helgen?", "nob_Latn"),
        ("Kor mykje kostar billetten til Ålesund denne helga?", "nno_Latn"),
        ("Hvor meget koster billetten til Aarhus i denne weekend?", "dan_Latn"),
        ("Vi måste hinna handla mat innan affären stänger klockan nio.", "swe_Latn"),
        ("Wij hebben gisteren een lange wandeling door het bos gemaakt.", "nld_Latn"),
        ("Ons het gister lekker gebraai saam met ons bure in Pretoria.", "afr_Latn"),
        ("Hva gjør du etter møtet? Skal vi ta en kaffe i sentrum?", "nob_Latn"),
        ("Hvad laver du efter mødet? Skal vi drikke en kop kaffe sammen?", "dan_Latn"),
        ("Click here to manage your subscription and email notifications.", "eng_Latn"),
        ("CREATE TABLE metrics (ts BIGINT, latency_us DOUBLE PRECISION);", "zxx_Zxxx"),
    ],
    "austro": [
        ("Kemarin saya naik mobil ke kantor di Jakarta, jalanan macet banget.", "ind_Latn"),
        ("Kamu tidak bisa ikut rapat besok? Nanti aku kabari lewat pesan ya.", "ind_Latn"),
        ("Semalam saya pandu kereta ke pejabat di Kuala Lumpur, seronok betul.", "msa_Latn"),
        ("Awak boleh datang ke kedai petang ini? Jom kita makan tengah hari.", "msa_Latn"),
        ("Sugeng enjang pak, matur nuwun sanget sampun maringi pitulungan dinten punika.", "jav_Latn"),
        ("Aku arep lunga menyang pasar tuku beras lan sayuran sesuk esuk.", "jav_Latn"),
        ("Magandang umaga po, maraming salamat sa tulong ninyo kahapon sa Maynila.", "tgl_Latn"),
        ("Hindi ko pa alam kung kailan kami pupunta sa palengke bukas.", "tgl_Latn"),
        ("Maayong buntag, daghang salamat sa imong tabang kagahapon dinhi sa Sugbo.", "ceb_Latn"),
        ("Wala pa ko kahibalo kung kanus-a ta moadto sa merkado ugma.", "ceb_Latn"),
        ("Uang tiket kereta api sudah saya transfer kemarin sore dari Bandung.", "ind_Latn"),
        ("Duit tiket bas percuma itu sudah diberikan di stesen Pulau Pinang.", "msa_Latn"),
        ("Kula badhe tindak dhateng Yogyakarta minggu ngajeng kaliyan kulawarga.", "jav_Latn"),
        ("Kumusta ka na? Sana magkita tayo sa susunod na linggo sa Quezon City.", "tgl_Latn"),
        ("Nindot kaayo ang panahon karon diri sa Davao, mangaon ta ug panihapon.", "ceb_Latn"),
        ("Harga bensin di Surabaya naik lagi bulan ini, lumayan berat.", "ind_Latn"),
        ("Harga petrol di Johor Bahru kekal sama pada minggu hadapan.", "msa_Latn"),
        ("Please reset your password using the verification link sent to your inbox.", "eng_Latn"),
        ("docker compose up -d --build && curl -fsS http://127.0.0.1:8080/health", "zxx_Zxxx"),
        ("Saan ka pupunta mamayang gabi? Huwag mong kalimutan ang payong mo.", "tgl_Latn"),
    ],
    "bantu": [
        ("Sawubona mngani wami, ngiyabonga kakhulu ngosizo lwakho namhlanje.", "zul_Latn"),
        ("Yebo, ngizofika ekhaya manje bese sipheka ukudla kwakusihlwa.", "zul_Latn"),
        ("Molo bhuti, enkosi kakhulu ngokundinceda ngoku eKapa.", "xho_Latn"),
        ("Ewe, ndiyabulela kakhulu, ndiza kufika ngomso ekuseni.", "xho_Latn"),
        ("Ke a leboha haholo, ke tla fihla hae kajeno mantsiboea.", "sot_Latn"),
        ("Dumela ntate, re tla kopana hosane hoseng ofising ya Maseru.", "sot_Latn"),
        ("Ke a leboga thata, re tla bonana gompieno kwa Gaborone.", "tsn_Latn"),
        ("Dumela mma, ke kopa o tle ka moso mo mosong kwa tirong.", "tsn_Latn"),
        ("Subscribe now to receive weekly updates directly in your mailbox.", "eng_Latn"),
        ("SELECT count(*) FROM events WHERE status_code >= 500;", "zxx_Zxxx"),
    ],
    "west_slavic": [
        ("Děkuji moc, protože teď opravdu nemám čas jít do města v Praze.", "ces_Latn"),
        ("Vůbec nevím, kde jsem nechal klíče od auta včera večer.", "ces_Latn"),
        ("Příští týden pojedu vlakem do Brna navštívit rodinu.", "ces_Latn"),
        ("Ďakujem veľmi pekne, teraz som v Bratislave a zajtra sa uvidíme.", "slk_Latn"),
        ("Vôbec neviem, prečo vlak meškal skoro celú hodinu.", "slk_Latn"),
        ("Budúci týždeň pôjdem do Košíc navštíviť starých rodičov.", "slk_Latn"),
        ("Dziękuję bardzo za pomoc, jutro rano jadę pociągiem do Krakowa.", "pol_Latn"),
        ("Wczoraj wieczorem poszliśmy na spacer wzdłuż rzeki w Warszawie.", "pol_Latn"),
        ("Your session has expired. Please log in again to continue.", "eng_Latn"),
        ("curl -H 'Authorization: Bearer tok_12345' https://api.example.com/v1", "zxx_Zxxx"),
    ],
    "cyrillic": [
        ("Благодарам многу, зошто не дојде вчера во Скопје на состанокот?", "mkd_Cyrl"),
        ("Утре ќе одиме кај пријателите, куќата е многу блиску до центарот.", "mkd_Cyrl"),
        ("Хвала пуно, доћи ћу сутра у Београд чим завршим посао.", "srp_Cyrl"),
        ("Не знам где је оставио кључеве од куће и аутомобила.", "srp_Cyrl"),
        ("Благодаря много за помощта, утре ще пътувам към София.", "bul_Cyrl"),
        ("Вчера говорихме дълго за новия проект и всички са съгласни.", "bul_Cyrl"),
        ("Привіт, дякую за допомогу, зараз їду потягом до Києва.", "ukr_Cyrl"),
        ("Сьогодні ввечері ми зустрінемося біля станції метро у Львові.", "ukr_Cyrl"),
        ("Дзякуй вялікі, сёння вельмі добрае надвор'е ў Мінску.", "bel_Cyrl"),
        ("Спасибо большое за приглашение, завтра приеду в Москву утром.", "rus_Cyrl"),
        ("Не можам да поверувам дека толку брзо помина целата недела.", "mkd_Cyrl"),
        ("Молим те позови ме вечерас када стигнеш кући из Новог Сада.", "srp_Cyrl"),
        ("Искам да купя пресен хляб и мляко от магазина на ъгъла.", "bul_Cyrl"),
        ("Будь ласка, надішли мені цей документ ще раз на електронну пошту.", "ukr_Cyrl"),
        ("Заўтра раніцай я паеду да бацькоў у Гродна на выходныя.", "bel_Cyrl"),
        ("Пожалуйста, проверь расписание поездов на завтрашний вечер.", "rus_Cyrl"),
        ("Какво ще правиш през уикенда? Можем да отидем на планина.", "bul_Cyrl"),
        ("Колку чини билетот за автобус до Охрид оваа сабота?", "mkd_Cyrl"),
        ("Click the button below to confirm your email address.", "eng_Latn"),
        ("Traceback (most recent call last): File 'app.py', line 42, in main", "zxx_Zxxx"),
    ],
    "lat_celtic": [
        ("Gallia est omnis divisa in partes tres, quarum unam incolunt Belgae.", "lat_Latn"),
        ("Quidquid id est, timeo Danaos et dona ferentes in urbe nostra.", "lat_Latn"),
        ("Nihil novi sub sole, sed tempus fugit et omnia mutantur.", "lat_Latn"),
        ("Bore da, diolch yn fawr iawn am eich cymorth heddiw yng Nghaerdydd.", "cym_Latn"),
        ("Rydw i'n mynd i'r siop yfory i brynu bara a llaeth i'r teulu.", "cym_Latn"),
        ("Ble wyt ti'n byw nawr? Mae'r tywydd yn braf iawn yn Aberystwyth.", "cym_Latn"),
        ("Dia duit, go raibh míle maith agat as do chabhair inniu i mBaile Átha Cliath.", "gle_Latn"),
        ("Tá mé ag dul go Gaillimh amárach ar an traein le mo chairde.", "gle_Latn"),
        ("Please review our privacy policy before submitting the form.", "eng_Latn"),
        ("https://example.org/api/v2/items?limit=50&offset=100", "zxx_Zxxx"),
    ],
    "iberian": [
        ("Bos días, moitas grazas por vir hoxe á reunión en Santiago.", "glg_Latn"),
        ("Onte choveu moito na Coruña, pero hoxe vai moi bo tempo.", "glg_Latn"),
        ("Avui fa molt bon temps a Barcelona, gràcies per tot això.", "cat_Latn"),
        ("Demà al matí anirem amb tren fins a Girona amb els amics.", "cat_Latn"),
        ("Muito obrigado pela ajuda, amanhã de manhã vou ao escritório em Lisboa.", "por_Latn"),
        ("Ontem à noite jantámos num restaurante muito bom no Porto.", "por_Latn"),
        ("Muchas gracias por tu ayuda, mañana nos vemos en la estación de Madrid.", "spa_Latn"),
        ("Ayer por la tarde estuvimos paseando por el parque en Sevilla.", "spa_Latn"),
        ("This website uses cookies to personalize content and analyze traffic.", "eng_Latn"),
        ("npm run build && pytest -q tests/test_lect_api.py", "zxx_Zxxx"),
    ],
    "indic_native": [
        ("নমস্কাৰ, আপুনি কেনে আছে? আজি গুৱাহাটীত বতৰ বহুত ভাল।", "asm_Beng"),
        ("মই কাইলৈ ৰাতিপুৱা বজাৰলৈ গৈ শাক-পাচলি কিনিম।", "asm_Beng"),
        ("নমস্কার, আপনি কেমন আছেন? আজ কলকাতায় আবহাওয়া খুব সুন্দর।", "ben_Beng"),
        ("আমি কাল সকালে ট্রেনে করে বাড়ি ফিরে যাব।", "ben_Beng"),
        ("नमस्कार, तुम्ही कसे आहात? आज पुण्यात हवामान खूप छान आहे.", "mar_Deva"),
        ("मी उद्या सकाळी लवकर ऑफिसला जाणार आहे, धन्यवाद.", "mar_Deva"),
        ("नमस्ते, तपाईंलाई कस्तो छ? आज काठमाडौंमा मौसम धेरै राम्रो छ।", "nep_Deva"),
        ("म भोलि बिहान साथीहरूसँग पोखरा घुम्न जाँदैछु, धन्यवाद।", "nep_Deva"),
        ("नमस्ते, आप कैसे हैं? आज दिल्ली में मौसम बहुत अच्छा है।", "hin_Deva"),
        ("मैं कल सुबह ट्रेन से जयपुर जाने वाला हूँ, बहुत धन्यवाद।", "hin_Deva"),
    ],
    "arab_turk_cjk": [
        ("مرحباً، كيف حالك اليوم؟ سأذهب إلى المكتب غداً صباحاً في القاهرة.", "ara_Arab"),
        ("سلام، حالت چطوره؟ امروز هوای تهران خیلی خوب است، ممنون از کمکت.", "fas_Arab"),
        ("السلام علیکم، آپ کیسے ہیں؟ کل صبح میں لاہور جا رہا ہوں، شکریہ۔", "urd_Arab"),
        ("سڵاو، چۆنیت؟ ئەمڕۆ لە هەولێر کەشوهەوا زۆر خۆشە، زۆر سوپاس.", "kur_Arab"),
        ("Sabah Bakıda hava çox yaxşı olacaq, mən şəhərə gedirəm.", "aze_Latn"),
        ("Yarın sabah İstanbul'da toplantım var, teşekkür ederim.", "tur_Latn"),
        ("Ertaga ertalab Toshkentga boraman, yordamingiz uchun katta rahmat.", "uzb_Latn"),
        ("今天天气很不错，我们下午一起去图书馆复习功课吧。", "zho_Hans"),
        ("今天天氣很不錯，我們下午一起去圖書館複習功課吧。", "zho_Hant"),
        ("你今日食咗飯未呀？一陣間我哋一齊去茶餐廳飲奶茶好唔好？", "yue_Hant"),
    ],
}

SHARD_TO_CANARY_BANK: dict[str, tuple[str, int]] = {
    "aud_00": ("bcms", 0),
    "aud_01": ("bcms", 10),
    "aud_02": ("bcms", 20),
    "aud_03": ("nordic", 0),
    "aud_04": ("nordic", 10),
    "aud_05": ("austro", 0),
    "aud_06": ("austro", 10),
    "aud_07": ("bantu", 0),
    "aud_08": ("west_slavic", 0),
    "aud_09": ("cyrillic", 0),
    "aud_10": ("cyrillic", 10),
    "aud_11": ("lat_celtic", 0),
    "aud_12": ("iberian", 0),
    "aud_13": ("indic_native", 0),
    "aud_14": ("arab_turk_cjk", 0),
}

# ===========================================================================
# WAVE 2: All 25 Romanized Languages Colloquial + Ultra-Short (14 shards x 4,000 = 56,000)
# ===========================================================================
WAVE2_SPEC: dict[str, Any] = {
    "wave": "wave2_romanized",
    "total_target": 56000,
    "composition_guide": (
        "For shards rom_00..12, EVERY language MUST include ~30% short 1-3 word everyday chat replies/phrases "
        "(6-24 chars) and ~70% natural informal social/WhatsApp/YouTube messages (20-95 chars). "
        "Shard rom_13 is 100% ultra-short 1-3 word everyday romanized phrases (4-30 chars). "
        "Zero textbook stiffness; keep top 2-word prefix frequency <= 5% per language."
    ),
    "shards": {
        "rom_00": {
            "role": "Colloquial Cyrillic-to-Latin: Russian & Ukrainian (6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": False,
            "label_targets": {"rus_Latn": 2200, "ukr_Latn": 1800},
            "rules": {
                "rus_Latn": "60% informal Russian chat translit (privet, spasibo, horosho/khorosho, kak dela, pozhaluysta, seychas, konechno, zdes, vchera, zavtra, poehali, normalno, poniatno) + 25% standard BGN/ISO translit + 15% short 1-3w chat replies. Unmistakably Russian.",
                "ukr_Latn": "60% informal Ukrainian chat translit (pryvit, dyakuyu, yak spravy, zaraz, dobre, bud laska, shcho, vzhe, sohodni, vchora, tse, duzhe, tilky, kryto) + 25% official KMU translit + 15% short 1-3w replies. Clearly distinct from Russian.",
            },
        },
        "rom_01": {
            "role": "Colloquial Cyrillic-to-Latin: Bulgarian & Macedonian (6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": False,
            "label_targets": {"bul_Latn": 2000, "mkd_Latn": 2000},
            "rules": {
                "bul_Latn": "60% informal Bulgarian shlyokavitsa/chat Latin (zdravei, blagodarya, kak si, kakvo stava, dobre sam, sega, utre, zashto, tuk, vsichko, with ~25% classic digit shlyokavitsa 4/6 like 4ovek/6te/za6to/ni6to) + 25% standard romanization + 15% 1-3w chat replies.",
                "mkd_Latn": "60% informal Macedonian chat Latin (zdravo, blagodaram, kako si, sto pravis, zosto, sega, utre, doma, mnogu, ke dojdam, ne znam, fala mnogu, ubavo, kade si) + 25% standard romanization + 15% 1-3w replies. Clearly separated from Bulgarian and Serbian.",
            },
        },
        "rom_02": {
            "role": "Pan-Dialect Real-World Arabizi (`ara_Latn`, 4 regions x 1,000, pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"ara_Latn": 4000},
            "rules": {
                "ara_Latn": "Pure ASCII real-world Arabic chat evenly split: 1,000 Egyptian (ezayak, 3amel eh, mashy, keda, delwa2ty, 7abiby, 3ayez), 1,000 Levantine (kifak, shu akhbarak, yalla, 3anjad, ktir, baddi, halla2), 1,000 Gulf/Saudi (keefak, shlonak, wallah, marra, alheen, y3tik al3afya, abgha), 1,000 Maghrebi Darija (labas, kidayr, wach, chokran bzaf, machi mochkil, 3afak, fin rak daba, mezyan). Keep Arabizi numeral rate (2/3/5/7/8/9) between 40% and 70% overall, and include ~30% short 1-3 word chat replies.",
            },
        },
        "rom_03": {
            "role": "Colloquial Roman Urdu & Iranian Finglish (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"urd_Latn": 2200, "fas_Latn": 1800},
            "rules": {
                "urd_Latn": "Pure ASCII Pakistani Roman Urdu WhatsApp/SMS with unmistakable Urdu Perso-Arabic vocabulary (assalam o alaikum, shukriya, khuda hafiz, waqt, masla, zaroor, kyunke, tabeeyat, intezar, meherbani, aapka, humara, faisla, khayal, munasib, jazakallah, mashallah, Lahore/Karachi context). Include ~30% short 1-3w phrases.",
                "fas_Latn": "Pure ASCII Iranian colloquial Finglish (salam chetori, kheili mamnoon, khaste nabashi, farda mibinamet, che khabar, man alan khoonam, mersi, behet zang mizanam, chera nayoomadi, ghorboonet, khodahafez). Include ~30% short 1-3w phrases.",
            },
        },
        "rom_04": {
            "role": "Colloquial Assamese & Sinhala Romanization (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"asm_Latn": 2600, "sin_Latn": 1400},
            "rules": {
                "asm_Latn": "Pure ASCII natural Assamese chat (nomoskar, kene asa, bhal ne, dhonyobad, moi ghorot asu, aji boroxun dise, tumi kot asa, khana khala ne, xomoy, kotha, bor bhal lagil, ki korisa, jabo lagibo). Must carry unmistakable Assamese morphology (-sa/-su/-ise/moi/xomoy/ghorot), strictly distinct from Bengali. Include ~30% short 1-3w replies.",
                "sin_Latn": "Pure ASCII natural Singlish/Sinhala chat (ayubowan, kohomada, hondai, sthuthiyi, mama gedara inne, oya koheda, ada mokada karanne, heta hamuwemu, hari lassanai, kanna yamu, bohoma sthuthiyi). Include ~30% short 1-3w replies.",
            },
        },
        "rom_05": {
            "role": "Colloquial Hindi & Thai Romanization (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"hin_Latn": 2600, "tha_Latn": 1400},
            "rules": {
                "hin_Latn": "Pure ASCII natural Hindi Hinglish chat with unmistakably Hindi Sanskrit/Tadbhava everyday phrasing (namaste, kya haal hai, dhanyawad, kal milte hain, ghar pahunch gaya, khana kha liya, thik hai bhai, samay nahi mila, jaldi aao, padhai kaisi chal rahi hai, swagat, parivar). Strictly separated from Urdu/Marathi/Nepali. Include ~30% short 1-3w phrases.",
                "tha_Latn": "Pure ASCII informal Thai karaoke/chat romanization (sawasdee krab/ka, sabai dee mai, khob khun mak, pai nai ma, kin khao ru yang, mai pen rai, aroy mak, jing lor, phung nee jer kan, rak na, ng่วง/nguang). Include ~30% short 1-3w phrases.",
            },
        },
        "rom_06": {
            "role": "Colloquial Gujarati & Greeklish Romanization (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"guj_Latn": 2500, "ell_Latn": 1500},
            "rules": {
                "guj_Latn": "Pure ASCII natural Gujarati chat (kem cho, majama chu, aabhar, tame kya cho, aaje ghare chu, saru che, jamvanu thayu, kale malishu, su karo cho, khub saras, avjo, tamaru naam su che). Unmistakably Gujarati (cho/chu/che/tame/hu/su). Include ~30% short 1-3w phrases.",
                "ell_Latn": "Pure ASCII real-world Greeklish chat (kalimera, ti kaneis, kala eimai, euxaristo poli, pou eisai tora, tha ta poume avrio, den ksero, pame gia kafe, kalinixta, ola kala, parakalo, xronia polla). Include ~30% short 1-3w phrases.",
            },
        },
        "rom_07": {
            "role": "Colloquial Nepali & Malayalam Romanization (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"nep_Latn": 2500, "mal_Latn": 1500},
            "rules": {
                "nep_Latn": "Pure ASCII natural Nepali chat (namaste, kasto chha, thik chha, dhanyabad, ma ghar ma chu, khana khanu bhayo, aja k garne, bholi bhetaula, tapai kata hunuhunchha, dherai ramro, sanchai hunuhunchha, kati bajyo). Unmistakably Nepali (chha/bhayo/tapai/hunuhunchha). Include ~30% short 1-3w phrases.",
                "mal_Latn": "Pure ASCII natural Manglish/Malayalam chat (namaskaram, sukhamano, nandi, njan veettil aanu, nee evideya, entha vishesham, bhakshanam kazhicho, naale kaanam, valare nannayi, shari machane, evide poyi). Unmistakably Malayalam. Include ~30% short 1-3w phrases.",
            },
        },
        "rom_08": {
            "role": "Colloquial Odia & Tamil Romanization (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"ori_Latn": 2500, "tam_Latn": 1500},
            "rules": {
                "ori_Latn": "Pure ASCII natural Odia chat (namaskar, kemiti achha, bhala achi, dhanyabad, mu ghare achi, aji kana karucha, khaiba hela ki, kali dekha haba, tame kouthi achha, bahut badhia, kana khabar, chala jiba). Unmistakably Odia (kemiti/achha/achi/mu/tame/kana). Include ~30% short 1-3w phrases.",
                "tam_Latn": "Pure ASCII natural Tanglish/Tamil chat (vanakkam, eppadi irukinga, nalla iruken, nandri, naan veetla iruken, neenga enga irukinga, saaptingala, naalaikku paarkalam, romba nalla iruku, enna panra, sari machi). Unmistakably Tamil. Include ~30% short 1-3w phrases.",
            },
        },
        "rom_09": {
            "role": "Colloquial Bengali & Kannada Romanization (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"ben_Latn": 2400, "kan_Latn": 1600},
            "rules": {
                "ben_Latn": "Pure ASCII natural Bengali Banglish chat (nomoshkar, kemon acho, bhalo achi, dhonnobad, ami bashay achi, ajke ki korcho, khawa hoyeche, kal dekha hobe, tumi kothay acho, khub bhalo, ki khobor, taratari esho). Strictly distinct from Assamese & Odia. Include ~30% short 1-3w phrases.",
                "kan_Latn": "Pure ASCII natural Kanglish/Kannada chat (namaskara, hegiddira, chennagiddini, dhanyavadagalu, naanu maneyalli iddini, neevu elliddira, oota aayta, naale sigona, tumba chennagide, enu madta iddira, sari guru). Unmistakably Kannada. Include ~30% short 1-3w phrases.",
            },
        },
        "rom_10": {
            "role": "Colloquial Marathi & Telugu Romanization (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"mar_Latn": 2400, "tel_Latn": 1600},
            "rules": {
                "mar_Latn": "Pure ASCII natural Marathi chat (namaskar, kasa ahes, mi thik ahe, dhanyavad, aaj ghari ahe, jevan zhala ka, udya bhetuya, tumhi kuthe ahat, khup chan, kay chalay, lavkar ye, bara vatla). Unmistakably Marathi (ahe/ahes/ahat/zhala/mi/tumhi/kay). Include ~30% short 1-3w phrases.",
                "tel_Latn": "Pure ASCII natural Tenglish/Telugu chat (namaskaram, ela unnaru, bagunnanu, dhanyavadalu, nenu intlo unnanu, meeru ekkada unnaru, tinnara, repu kaluddam, chala bagundi, em chestunnaru, sare anna). Unmistakably Telugu. Include ~30% short 1-3w phrases.",
            },
        },
        "rom_11": {
            "role": "Colloquial Punjabi & Japanese Romaji (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"pan_Latn": 2200, "jpn_Latn": 1800},
            "rules": {
                "pan_Latn": "Pure ASCII natural Punjabi chat (sat sri akal, ki haal hai paaji, vadiya haan, dhanwad, tusi kithay ho, main ghar haan, roti kha layi, kal milange, bahut sohna, ki kar rahe ho, chalo chalde haan, chak de). Unmistakably Punjabi (tusi/vadiya/kithay/paaji/haan). Include ~30% short 1-3w phrases.",
                "jpn_Latn": "Pure ASCII informal Japanese Romaji chat/social/lyrics (ohayou gozaimasu, konnichiwa, arigatou gozaimasu, genki desu ka, chotto matte kudasai, ima ie ni iru yo, ashita aou ne, oishii ne, wakatta, hontou ni, otsukaresama, mata ne, sugoi). Include both spaced and semi-compact styles + ~30% short 1-3w phrases.",
            },
        },
        "rom_12": {
            "role": "Colloquial Korean Romanization & Chinese Pinyin (pure ASCII, 6-95 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 95],
            "ascii_only": True,
            "label_targets": {"kor_Latn": 2000, "zho_Latn": 2000},
            "rules": {
                "kor_Latn": "Pure ASCII informal Korean romanization chat/K-pop/social (annyeonghaseyo, gamsahamnida, jinjja, daebak, jal jinaesseo, bap meogeosseo, jigeum eodiyeyo, naeil bwayo, gwaenchanhayo, saranghae, gomawo, mianhae, arasseo). Include ~30% short 1-3w phrases.",
                "zho_Latn": "Pure ASCII natural toneless Mandarin Pinyin chat covering spaced ('ni zai gan ma ne', 'wo ming tian qu shang ban'), semi-compact ('nizai ganma', 'womingtian qu chifan'), and 'v' for ü ('nv hai zi', 'lv xing', 'lv cha')! Include ~30% short 1-3w phrases.",
            },
        },
        "rom_13": {
            "role": "Ultra-Short 1-3 Word Contrastive Romanized Vocabulary (10 weakest rom classes, pure ASCII, 4-32 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [4, 32],
            "max_words": 4,
            "ascii_only": True,
            "label_targets": {
                "asm_Latn": 500,
                "hin_Latn": 500,
                "urd_Latn": 500,
                "guj_Latn": 400,
                "nep_Latn": 400,
                "ori_Latn": 400,
                "ben_Latn": 400,
                "mar_Latn": 400,
                "mkd_Latn": 250,
                "bul_Latn": 250,
            },
            "rules": {
                "_all": "Every entry MUST be 1-3 unmistakable everyday spoken words/short replies in natural chat spelling (zero shared international words, zero overlap with other shards). Focus on inflected verbs, pronouns+auxiliaries, greetings, time words, and short replies that uniquely identify each language.",
            },
        },
    },
}

# ===========================================================================
# WAVE 3: 77 Shared-Script Native Languages 1-3 Word Everyday Lexicon (14 shards x 4,000 = 56,000)
# ===========================================================================
WAVE3_SPEC: dict[str, Any] = {
    "wave": "wave3_lexicon",
    "total_target": 56000,
    "composition_guide": (
        "Strictly NEW 1-3 word everyday vocabulary (zero overlap with prior_lex_hashes.json from v0.4!). "
        "Mix: ~40% unmistakable single inflected verbs/nouns/adjectives/adverbs/greetings (no cognates like hotel/taxi/ok), "
        "~35% natural 2-word everyday pairs (verb+object, adj+noun, pronoun+verb), ~25% 3-word colloquial micro-phrases. "
        "~65% lowercase, ~35% sentence-case."
    ),
    "shards": {
        "lex_00": {"role": "West Germanic (eng, deu, nld, afr)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"eng_Latn": 1000, "deu_Latn": 1000, "nld_Latn": 1000, "afr_Latn": 1000}},
        "lex_01": {"role": "Nordic & Celtic (swe, nob, nno, dan, isl, cym, gle)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"swe_Latn": 550, "nob_Latn": 700, "nno_Latn": 700, "dan_Latn": 700, "isl_Latn": 450, "cym_Latn": 450, "gle_Latn": 450}},
        "lex_02": {"role": "Core Romance (fra, spa, por, ita, ron)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"fra_Latn": 800, "spa_Latn": 800, "por_Latn": 800, "ita_Latn": 800, "ron_Latn": 800}},
        "lex_03": {"role": "Iberian Minor, Latin, Basque, Esperanto, Maltese (cat, glg, lat, eus, epo, mlt)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"cat_Latn": 750, "glg_Latn": 750, "lat_Latn": 750, "eus_Latn": 600, "epo_Latn": 550, "mlt_Latn": 600}},
        "lex_04": {"role": "BCMS & Slovenian (hrv, srp, bos, slv)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"hrv_Latn": 1050, "srp_Latn": 1050, "bos_Latn": 1000, "slv_Latn": 900}},
        "lex_05": {"role": "West Slavic & Baltic (pol, ces, slk, lav, lit)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"pol_Latn": 800, "ces_Latn": 900, "slk_Latn": 900, "lav_Latn": 700, "lit_Latn": 700}},
        "lex_06": {"role": "Uralic, Albanian & Turkic (est, fin, hun, sqi, tur, aze, uzb)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"est_Latn": 550, "fin_Latn": 550, "hun_Latn": 550, "sqi_Latn": 500, "tur_Latn": 650, "aze_Latn": 650, "uzb_Latn": 550}},
        "lex_07": {"role": "Austronesian, Vietnamese & Maori (ind, msa, tgl, ceb, jav, vie, mri)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"ind_Latn": 650, "msa_Latn": 650, "tgl_Latn": 600, "ceb_Latn": 600, "jav_Latn": 600, "vie_Latn": 500, "mri_Latn": 400}},
        "lex_08": {"role": "East/West African Latin (swa, hau, yor, som, lug, sna)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"swa_Latn": 750, "hau_Latn": 700, "yor_Latn": 700, "som_Latn": 650, "lug_Latn": 600, "sna_Latn": 600}},
        "lex_09": {"role": "Southern Bantu Latin (zul, xho, sot, tsn, tso)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"zul_Latn": 900, "xho_Latn": 900, "sot_Latn": 800, "tsn_Latn": 800, "tso_Latn": 600}},
        "lex_10": {"role": "East & Turkic/Mongolic Cyrillic (rus, ukr, bel, kaz, mon)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"rus_Cyrl": 900, "ukr_Cyrl": 900, "bel_Cyrl": 800, "kaz_Cyrl": 700, "mon_Cyrl": 700}},
        "lex_11": {"role": "South Slavic Cyrillic (bul, mkd, srp_Cyrl)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"bul_Cyrl": 1300, "mkd_Cyrl": 1350, "srp_Cyrl": 1350}},
        "lex_12": {"role": "Arabic-Script 4 Languages (ara, fas, urd, kur)", "target_rows": 4000, "min_rows": 3840, "space_delimited": True, "label_targets": {"ara_Arab": 1100, "fas_Arab": 1000, "urd_Arab": 1000, "kur_Arab": 900}},
        "lex_13": {"role": "Shared Indic & CJK/Jpan (hin, mar, nep, ben, asm, zho_Hans, zho_Hant, yue_Hant, jpn_Jpan)", "target_rows": 4000, "min_rows": 3840, "space_delimited": False, "label_targets": {"hin_Deva": 450, "mar_Deva": 500, "nep_Deva": 500, "ben_Beng": 450, "asm_Beng": 500, "zho_Hans": 400, "zho_Hant": 450, "yue_Hant": 450, "jpn_Jpan": 300}},
    },
}

# ===========================================================================
# WAVE 4: 14 Cousin Shibboleths + All 24 Diacritic/Tonal ASCII Phone Typing (9 shards x 4,000 = 36,000)
# ===========================================================================
WAVE4_SPEC: dict[str, Any] = {
    "wave": "wave4_cousin_ascii",
    "total_target": 36000,
    "shards": {
        "cousin_00": {
            "role": "1-5 word diagnostic shibboleths: BCMS/Slv & Nordic/West-Germanic (3-55 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [3, 55],
            "max_words": 6,
            "ascii_only": False,
            "label_targets": {"hrv_Latn": 600, "srp_Latn": 600, "bos_Latn": 600, "slv_Latn": 350, "nob_Latn": 450, "nno_Latn": 450, "dan_Latn": 450, "nld_Latn": 250, "afr_Latn": 250},
        },
        "cousin_01": {
            "role": "1-5 word diagnostic shibboleths: Austronesian, Bantu, West Slavic & Iberian/Celtic (3-55 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [3, 55],
            "max_words": 6,
            "ascii_only": False,
            "label_targets": {"msa_Latn": 450, "ind_Latn": 450, "jav_Latn": 300, "tgl_Latn": 350, "ceb_Latn": 350, "zul_Latn": 350, "xho_Latn": 350, "sot_Latn": 250, "tsn_Latn": 250, "ces_Latn": 300, "slk_Latn": 300, "glg_Latn": 300},
        },
        "cousin_02": {
            "role": "1-5 word diagnostic shibboleths: Cyrillic & Turkic/Romance/Latin cousins (3-55 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [3, 55],
            "max_words": 6,
            "ascii_only": False,
            "label_targets": {"mkd_Cyrl": 550, "srp_Cyrl": 550, "bul_Cyrl": 450, "ukr_Cyrl": 400, "bel_Cyrl": 350, "rus_Cyrl": 300, "aze_Latn": 300, "tur_Latn": 250, "uzb_Latn": 250, "cat_Latn": 200, "por_Latn": 200, "lat_Latn": 200},
        },
        "cousin_03": {
            "role": "1-5 word diagnostic shibboleths: Non-Latin Indic, Arabic-script & CJK/Jpan cousins (2-55 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [2, 55],
            "max_words": 7,
            "ascii_only": False,
            "label_targets": {"asm_Beng": 500, "ben_Beng": 450, "mar_Deva": 500, "nep_Deva": 500, "hin_Deva": 350, "ara_Arab": 300, "fas_Arab": 350, "urd_Arab": 350, "kur_Arab": 250, "zho_Hans": 150, "zho_Hant": 150, "yue_Hant": 150},
        },
        "ascii_00": {
            "role": "Pure-ASCII toneless Vietnamese & ASCII Polish phone chat (6-90 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 90],
            "ascii_only": True,
            "label_targets": {"vie_Latn": 2500, "pol_Latn": 1500},
        },
        "ascii_01": {
            "role": "Pure-ASCII diacritic-stripped Romanian, Hungarian & Turkish phone chat (6-90 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 90],
            "ascii_only": True,
            "label_targets": {"ron_Latn": 1500, "hun_Latn": 1500, "tur_Latn": 1000},
        },
        "ascii_02": {
            "role": "Pure-ASCII diacritic-stripped BCMS & Slovenian phone chat (6-90 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 90],
            "ascii_only": True,
            "label_targets": {"srp_Latn": 1000, "hrv_Latn": 1000, "bos_Latn": 1000, "slv_Latn": 1000},
        },
        "ascii_03": {
            "role": "Pure-ASCII diacritic-stripped Czech, Slovak, Azerbaijani & Baltic/Estonian phone chat (6-90 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 90],
            "ascii_only": True,
            "label_targets": {"ces_Latn": 800, "slk_Latn": 800, "aze_Latn": 800, "lit_Latn": 600, "lav_Latn": 500, "est_Latn": 500},
        },
        "ascii_04": {
            "role": "Pure-ASCII diacritic-stripped Romance, German, Nordic & Yoruba phone chat (6-90 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 90],
            "ascii_only": True,
            "label_targets": {"fra_Latn": 700, "spa_Latn": 700, "por_Latn": 700, "deu_Latn": 600, "cat_Latn": 300, "glg_Latn": 300, "isl_Latn": 250, "swe_Latn": 250, "yor_Latn": 200},
        },
    },
}

# ===========================================================================
# WAVE 5: 32-Language Short Loanwords + 14 Real Bilingual Code-Switching Pairs (7 shards x 4,000 = 28,000)
# ===========================================================================
WAVE5_SPEC: dict[str, Any] = {
    "wave": "wave5_mixed",
    "total_target": 28000,
    "shards": {
        "loan_00": {
            "role": "Short utterances with 1-3 embedded English loanwords: 8 Western/Northern Europe Latin languages (12-85 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [12, 85],
            "require_embedded_ascii_word": True,
            "label_targets": {"deu_Latn": 500, "fra_Latn": 500, "spa_Latn": 500, "por_Latn": 500, "ita_Latn": 500, "nld_Latn": 500, "swe_Latn": 500, "nob_Latn": 500},
        },
        "loan_01": {
            "role": "Short utterances with 1-3 embedded English loanwords: 8 Central/Eastern/Global Latin languages (12-85 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [12, 85],
            "require_embedded_ascii_word": True,
            "label_targets": {"pol_Latn": 500, "ces_Latn": 500, "hun_Latn": 500, "ron_Latn": 500, "tur_Latn": 500, "vie_Latn": 500, "ind_Latn": 500, "msa_Latn": 500},
        },
        "loan_02": {
            "role": "Short utterances with 1-3 embedded English loanwords: 8 East/SE Asian & Slavic Non-Latin languages (10-85 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [10, 85],
            "require_embedded_ascii_word": True,
            "label_targets": {"zho_Hans": 500, "zho_Hant": 500, "yue_Hant": 500, "jpn_Jpan": 500, "kor_Hang": 500, "tha_Thai": 500, "rus_Cyrl": 500, "ukr_Cyrl": 500},
        },
        "loan_03": {
            "role": "Short utterances with 1-3 embedded English loanwords: 8 Arabic/South Asian/Hebrew/Greek Non-Latin languages (12-85 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [12, 85],
            "require_embedded_ascii_word": True,
            "label_targets": {"ara_Arab": 500, "fas_Arab": 500, "urd_Arab": 500, "heb_Hebr": 500, "ell_Grek": 500, "hin_Deva": 500, "ben_Beng": 500, "tam_Taml": 500},
        },
        "cs_00": {
            "role": "Real bilingual code-switching with clear matrix language (>=65% syntax): Hinglish-Eng, Roman Urdu-Eng, Spanglish, Taglish (18-120 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [18, 120],
            "require_embedded_ascii_word": True,
            "label_targets": {"hin_Latn": 1200, "urd_Latn": 800, "spa_Latn": 1000, "tgl_Latn": 1000},
        },
        "cs_01": {
            "role": "Real bilingual code-switching with clear matrix language (>=65% syntax): Franglais, Denglisch, Indoglish, Manglish, Arabizi-Eng/Fr (18-120 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [18, 120],
            "require_embedded_ascii_word": True,
            "label_targets": {"fra_Latn": 800, "deu_Latn": 800, "ind_Latn": 800, "msa_Latn": 800, "ara_Latn": 800},
        },
        "cs_02": {
            "role": "Real bilingual code-switching with clear matrix language (>=65% syntax): Cantonese-Eng, Mandarin-Eng, Runglish, Konglish, Janglish (12-110 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [12, 110],
            "require_embedded_ascii_word": True,
            "label_targets": {"yue_Hant": 1000, "zho_Hans": 800, "rus_Cyrl": 800, "kor_Hang": 700, "jpn_Jpan": 700},
        },
    },
}

# ===========================================================================
# WAVE 6: T7 Hard zxx + Real und Entities + 40-Language Entity-Rich Clean Negatives (6 shards x 4,000 = 24,000)
# ===========================================================================
WAVE6_SPEC: dict[str, Any] = {
    "wave": "wave6_noise_entities",
    "total_target": 24000,
    "shards": {
        "zxx_00": {
            "role": "Real-world programming/config `zxx_Zxxx` snippets (Python/JS/TS/Rust/Go/C++/SQL/GraphQL/Bash/Regex/HTML/CSS/Dockerfile/YAML/TOML/JSON, 6-140 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [6, 140],
            "label_targets": {"zxx_Zxxx": 4000},
        },
        "zxx_01": {
            "role": "Real-world logs, stack traces, URLs/HTTP, JWT/hashes, cron, LaTeX math, chemical formulas, SKUs/IBANs/VINs, multi-script keyboard smashes (`zxx_Zxxx`, 5-140 chars)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [5, 140],
            "label_targets": {"zxx_Zxxx": 4000},
        },
        "zxx_und_02": {
            "role": "Hard boundary short `zxx_Zxxx` (2,000 short file paths, env vars, CLI flags, semver, dates, plates, codes) + `und_Zyyy` (2,000 bare brand/product models & international acronyms)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [2, 85],
            "label_targets": {"zxx_Zxxx": 2000, "und_Zyyy": 2000},
        },
        "und_03": {
            "role": "Real-world `und_Zyyy`: bare global person names (1,500), bare city/place names (1,000), emoji/punctuation/onomatopoeia (700), genuinely cousin-indeterminate 1-2w phrases (800)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [2, 65],
            "label_targets": {"und_Zyyy": 4000},
        },
        "clean_ent_04": {
            "role": "Entity-rich CLEAN prose negatives (20 Latin langs x 200): real sentences containing numbers, dates, prices, emails, URLs, or model IDs (protects <=1% FPR!)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [18, 140],
            "require_digit_or_symbol": True,
            "label_targets": {
                "eng_Latn": 200, "deu_Latn": 200, "fra_Latn": 200, "spa_Latn": 200, "por_Latn": 200,
                "ita_Latn": 200, "nld_Latn": 200, "pol_Latn": 200, "ces_Latn": 200, "slk_Latn": 200,
                "hrv_Latn": 200, "srp_Latn": 200, "ron_Latn": 200, "hun_Latn": 200, "swe_Latn": 200,
                "nob_Latn": 200, "dan_Latn": 200, "tur_Latn": 200, "vie_Latn": 200, "ind_Latn": 200,
            },
        },
        "clean_ent_05": {
            "role": "Entity-rich CLEAN prose negatives (20 Non-Latin langs x 200): real non-Latin sentences containing numbers, dates, prices, emails, URLs, or ASCII product IDs (protects <=1% FPR!)",
            "target_rows": 4000,
            "min_rows": 3840,
            "length_chars_range": [12, 140],
            "require_digit_or_symbol": True,
            "label_targets": {
                "zho_Hans": 200, "zho_Hant": 200, "yue_Hant": 200, "jpn_Jpan": 200, "kor_Hang": 200,
                "rus_Cyrl": 200, "ukr_Cyrl": 200, "bul_Cyrl": 200, "srp_Cyrl": 200, "ara_Arab": 200,
                "fas_Arab": 200, "urd_Arab": 200, "heb_Hebr": 200, "ell_Grek": 200, "tha_Thai": 200,
                "hin_Deva": 200, "mar_Deva": 200, "ben_Beng": 200, "tam_Taml": 200, "tel_Telu": 200,
            },
        },
    },
}


# ===========================================================================
# Standalone verify.py generators for Wave 1 (audit) and Waves 2..6 (spec-driven)
# ===========================================================================
VERIFY_WAVE1_PY = r'''#!/usr/bin/env python3
"""Closed-loop validator for Gemini Work v0.5 Wave 1 (15 blind audit shards, 60,150 rows)."""
from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno} invalid JSON: {e}") from e
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("in"))
    ap.add_argument("--out-dir", type=Path, default=Path("out"))
    args = ap.parse_args()

    valid_labels = set(json.loads((args.in_dir / "valid_labels.json").read_text(encoding="utf-8")))
    in_shards = sorted(args.in_dir.glob("aud_*.jsonl"))
    errors: list[str] = []
    total_in = 0
    total_out = 0
    by_shard: dict[str, dict] = {}

    for sp in in_shards:
        in_rows = _read_jsonl(sp)
        total_in += len(in_rows)
        in_ids = {r["id"] for r in in_rows}
        out_p = args.out_dir / sp.name
        if not out_p.exists():
            errors.append(f"Missing output shard: {out_p}")
            continue
        try:
            out_rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(str(e))
            continue

        seen: set[str] = set()
        bad_lbl = bad_conf = 0
        dist: Counter[str] = Counter()
        for r in out_rows:
            rid = r.get("id")
            lbl = r.get("label")
            conf = r.get("confidence")
            if rid not in in_ids:
                errors.append(f"{sp.name}: unknown id {rid!r}")
                break
            if rid in seen:
                errors.append(f"{sp.name}: duplicate id {rid!r}")
                break
            seen.add(rid)
            if lbl not in valid_labels:
                bad_lbl += 1
            else:
                dist[lbl] += 1
            if conf not in ("high", "medium", "low"):
                bad_conf += 1

        missing = len(in_ids) - len(seen)
        if missing > 0:
            errors.append(f"{sp.name}: missing {missing}/{len(in_ids)} ids")
        if bad_lbl > 0:
            errors.append(f"{sp.name}: {bad_lbl} invalid labels")
        if bad_conf > 0:
            errors.append(f"{sp.name}: {bad_conf} invalid confidence values (use high/medium/low)")
        if dist and len(seen) >= 200:
            top_l, top_c = dist.most_common(1)[0]
            if top_c > int(len(seen) * 0.65):
                errors.append(f"{sp.name}: collapsed distribution ({top_l} is {top_c}/{len(seen)})")
        total_out += len(seen)
        by_shard[sp.stem] = {"in": len(in_ids), "out": len(seen), "top5": dist.most_common(5)}

    print(json.dumps({"in": total_in, "out": total_out, "shards": by_shard, "error_count": len(errors)}, indent=2, ensure_ascii=False))
    if errors:
        print("\nFAILED CHECKS:")
        for e in errors[:50]:
            print("  -", e)
        return 1
    print("\nWAVE 1 ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''

VERIFY_SPEC_WAVE_PY = r'''#!/usr/bin/env python3
"""Closed-loop validator for Gemini Work v0.5 spec-driven Waves (Waves 2..6)."""
from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ARABIZI_DIGIT_RE = re.compile(r"[235789]")
ASCII_WORD_RE = re.compile(r"\b[A-Za-z][A-Za-z0-9_-]{1,20}\b")
ENTITY_RE = re.compile(r"([0-9]|@|://|\.com|\.org|\.net|/|#|%|[$€£¥])")
LATIN_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")
SCRIPT_RES = {
    "Cyrl": re.compile(r"[\u0400-\u052F]"),
    "Arab": re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]"),
    "Deva": re.compile(r"[\u0900-\u097F]"),
    "Beng": re.compile(r"[\u0980-\u09FF]"),
    "Taml": re.compile(r"[\u0B80-\u0BFF]"),
    "Telu": re.compile(r"[\u0C00-\u0C7F]"),
    "Thai": re.compile(r"[\u0E00-\u0E7F]"),
    "Grek": re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]"),
    "Hebr": re.compile(r"[\u0590-\u05FF]"),
    "Hang": re.compile(r"[\uAC00-\uD7AF\u1100-\u11FF\u3130-\u318F]"),
    "Hans": re.compile(r"[\u4E00-\u9FFF]"),
    "Hant": re.compile(r"[\u4E00-\u9FFF]"),
    "Jpan": re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]"),
}
NON_LATIN_ANY_RE = re.compile(
    r"[\u0370-\u03FF\u0400-\u052F\u0590-\u05FF\u0600-\u06FF\u0900-\u0DFF\u0E00-\u0EFF\u1000-\u109F\u1780-\u17FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]"
)


def _h64(s: str) -> str:
    return hashlib.blake2b(s.strip().casefold().encode("utf-8"), digest_size=8).hexdigest()


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno} invalid JSON: {e}") from e
    return rows


def _script_ok(text: str, label: str, *, allow_mixed: bool = False) -> bool:
    if label in ("zxx_Zxxx", "und_Zyyy"):
        return bool(text.strip())
    if label.endswith("_Latn"):
        return bool(LATIN_RE.search(text)) and not bool(NON_LATIN_ANY_RE.search(text))
    _, script = label.split("_", 1)
    pat = SCRIPT_RES.get(script)
    if pat is not None:
        return len(pat.findall(text)) >= (2 if allow_mixed else 1)
    return True


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("in"))
    ap.add_argument("--out-dir", type=Path, default=Path("out"))
    args = ap.parse_args()

    spec = json.loads((args.in_dir / "spec.json").read_text(encoding="utf-8"))
    wave = spec["wave"]
    prior_hashes: set[str] = set()
    prior_p = args.in_dir / "prior_hashes.json"
    if prior_p.exists():
        prior_hashes = set(json.loads(prior_p.read_text(encoding="utf-8")))

    errors: list[str] = []
    global_seen: set[str] = set()
    total = 0
    dups = 0
    prior_dups = 0
    stats: dict[str, dict] = {}

    for shard_name, cfg in spec["shards"].items():
        out_p = args.out_dir / f"{shard_name}.jsonl"
        if not out_p.exists():
            errors.append(f"Missing output shard: {out_p}")
            continue
        try:
            rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(str(e))
            continue

        if len(rows) < int(cfg["min_rows"]):
            errors.append(f"{out_p.name}: only {len(rows)} rows (need >= {cfg['min_rows']})")

        allowed = set(cfg["label_targets"].keys())
        min_len, max_len = cfg.get("length_chars_range", [2, 52])
        max_words = cfg.get("max_words")
        space_delim = cfg.get("space_delimited")
        ascii_only = bool(cfg.get("ascii_only", False))
        req_loan = bool(cfg.get("require_embedded_ascii_word", False))
        req_ent = bool(cfg.get("require_digit_or_symbol", False))

        shard_lbl: Counter[str] = Counter()
        bad_lbl = bad_len = bad_script = bad_ascii = miss_loan = miss_ent = single_w = short_rom = 0
        ara_dig = ara_tot = 0
        prefix_counts: dict[str, Counter[str]] = {}

        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in allowed:
                bad_lbl += 1
                continue
            if not (min_len <= len(txt) <= max_len):
                bad_len += 1
            elif max_words is not None and len(txt.split()) > int(max_words):
                bad_len += 1
            elif wave == "wave3_lexicon":
                if space_delim:
                    nw = len(txt.split())
                    if not (1 <= nw <= 4):
                        bad_len += 1
                    elif nw == 1:
                        single_w += 1
                elif lbl in ("zho_Hans", "zho_Hant", "yue_Hant", "jpn_Jpan"):
                    if not (2 <= len(txt) <= 14):
                        bad_len += 1
                else:
                    nw = len(txt.split())
                    if not (1 <= nw <= 4):
                        bad_len += 1
                    elif nw == 1:
                        single_w += 1

            if wave == "wave2_romanized" and len(txt.split()) <= 3:
                short_rom += 1
            if not _script_ok(txt, lbl, allow_mixed=(req_loan or req_ent)):
                bad_script += 1
            if ascii_only and not txt.isascii():
                bad_ascii += 1
            if req_loan and not ASCII_WORD_RE.search(txt):
                miss_loan += 1
            if req_ent and not ENTITY_RE.search(txt):
                miss_ent += 1
            if lbl == "ara_Latn" and wave == "wave2_romanized":
                ara_tot += 1
                if ARABIZI_DIGIT_RE.search(txt):
                    ara_dig += 1

            h = _h64(txt)
            if h in prior_hashes:
                prior_dups += 1
            elif h in global_seen:
                dups += 1
            else:
                global_seen.add(h)
                shard_lbl[lbl] += 1
                k = txt.casefold()
                toks = k.split()
                pref = " ".join(toks[:2]) if len(toks) >= 3 else k[:8]
                prefix_counts.setdefault(lbl, Counter())[pref] += 1
            total += 1

        if bad_lbl > 0:
            errors.append(f"{out_p.name}: {bad_lbl} invalid labels")
        if bad_len > int(max(1, len(rows)) * 0.04):
            errors.append(f"{out_p.name}: {bad_len} rows outside length/word bounds")
        if bad_script > int(max(1, len(rows)) * 0.02):
            errors.append(f"{out_p.name}: {bad_script} rows failed script purity check")
        if ascii_only and bad_ascii > int(max(1, len(rows)) * 0.02):
            errors.append(f"{out_p.name}: {bad_ascii} non-ASCII rows (must be pure ASCII)")
        if req_loan and miss_loan > int(max(1, len(rows)) * 0.04):
            errors.append(f"{out_p.name}: {miss_loan} rows missing embedded ASCII token")
        if req_ent and miss_ent > int(max(1, len(rows)) * 0.05):
            errors.append(f"{out_p.name}: {miss_ent} rows missing numeric/entity/symbol token")
        if wave == "wave3_lexicon" and space_delim and len(rows) >= 200 and (single_w / len(rows)) < 0.25:
            errors.append(f"{out_p.name}: single-word ratio {single_w/len(rows):.1%} < 25%")
        if wave == "wave2_romanized" and shard_name != "rom_13" and len(rows) >= 200 and (short_rom / len(rows)) < 0.20:
            errors.append(f"{out_p.name}: 1-3 word short ratio {short_rom/len(rows):.1%} < 20%")
        if ara_tot >= 200 and not (0.32 <= (ara_dig / ara_tot) <= 0.78):
            errors.append(f"{out_p.name}: ara_Latn Arabizi numeral rate {ara_dig/ara_tot:.1%} outside 32%..78%")

        for lbl, tgt_n in cfg["label_targets"].items():
            min_n = int(tgt_n * 0.90)
            if shard_lbl[lbl] < min_n:
                errors.append(f"{out_p.name}: {lbl} has {shard_lbl[lbl]} unique new rows (need >= {min_n})")
            pc = prefix_counts.get(lbl)
            if pc and shard_lbl[lbl] >= 120 and lbl not in ("zxx_Zxxx", "und_Zyyy"):
                top_p, top_c = pc.most_common(1)[0]
                if top_c > max(15, int(shard_lbl[lbl] * 0.06)):
                    errors.append(
                        f"{out_p.name}: template repetition in {lbl} (prefix {top_p!r} appears {top_c}/{shard_lbl[lbl]})"
                    )

        stats[shard_name] = {
            "rows": len(rows),
            "unique_new": sum(shard_lbl.values()),
            **({"ara_digit_pct": round(ara_dig / max(1, ara_tot), 3)} if ara_tot else {}),
        }

    if dups > int(max(1, total) * 0.04):
        errors.append(f"Too many intra-wave duplicates: {dups}/{total}")
    if prior_dups > int(max(1, total) * 0.05):
        errors.append(f"Too many duplicates overlapping prior v0.2-v0.4 sets: {prior_dups}/{total}")

    print(
        json.dumps(
            {"wave": wave, "total": total, "unique_new": len(global_seen), "dups": dups, "prior_dups": prior_dups, "shards": stats, "error_count": len(errors)},
            indent=2,
            ensure_ascii=False,
        )
    )
    if errors:
        print("\nFAILED CHECKS:")
        for e in errors[:50]:
            print("  -", e)
        return 1
    print(f"\n{wave.upper()} ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _load_previously_audited_texts() -> set[str]:
    seen: set[str] = set()
    for path in PRIOR_AUDIT_MANIFESTS:
        if not path.exists():
            continue
        data = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(data, dict):
            for rec in data.values():
                if isinstance(rec, dict) and "text" in rec:
                    seen.add(str(rec["text"]).strip().casefold())
    return seen


def _build_wave1_audit(
    wave_dir: Path,
    private_root: Path,
    *,
    train_path: Path,
    model_path: Path,
    decontam: DecontamIndex,
    rng: random.Random,
) -> dict[str, Any]:
    label_to_shards: dict[str, list[str]] = {}
    label_to_cands: dict[str, list[str]] = {}
    all_quotas: dict[str, int] = {}
    shard_cands: dict[str, list[str]] = {}
    for cl in WAVE1_CLUSTERS:
        shards = cl["shards"]
        cands = cl["candidates"]
        for sh in shards:
            shard_cands[sh] = cands
        for lbl, q in cl["quotas"].items():
            label_to_shards[lbl] = shards
            label_to_cands[lbl] = cands
            all_quotas[lbl] = q

    prior_seen = _load_previously_audited_texts()
    print(f"  [Wave 1] Excluding {len(prior_seen):,} previously audited v0.2/v0.4 texts...", flush=True)

    # Reservoir sample up to 6x quota per class (cap 14,000/class) to mine top conflicts quickly
    reservoirs: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl in all_quotas}
    seen_counts: Counter[str] = Counter()
    cap_per_lbl = {lbl: min(14000, max(4000, q * 6)) for lbl, q in all_quotas.items()}

    print(f"  [Wave 1] Streaming {train_path} across {len(all_quotas)} target classes...", flush=True)
    dctx = zstd.ZstdDecompressor()
    with train_path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            obj = json.loads(line)
            lbl = obj.get("label")
            if lbl not in all_quotas:
                continue
            if obj.get("kind") != "native":
                continue
            src = str(obj.get("src", ""))
            if src not in CRAWL_SRCS:
                continue
            txt = obj["text"].strip()
            if not (14 <= len(txt) <= 220):
                continue
            if txt.casefold() in prior_seen:
                continue
            seen_counts[lbl] += 1
            n = seen_counts[lbl]
            cap = cap_per_lbl[lbl]
            buf = reservoirs[lbl]
            if len(buf) < cap:
                buf.append({"text": txt, "raw_label": lbl, "src": src})
            else:
                j = rng.randrange(n)
                if j < cap:
                    buf[j] = {"text": txt, "raw_label": lbl, "src": src}

    pool: list[dict[str, Any]] = []
    for lbl in sorted(reservoirs):
        pool.extend(reservoirs[lbl])
    print(f"  [Wave 1] Scoring {len(pool):,} sampled crawl rows with {model_path.name}...", flush=True)

    det = Detector(model_path=str(model_path))
    preds = det.detect_batch([r["text"] for r in pool])

    by_lbl_scored: dict[str, list[tuple[float, dict[str, Any]]]] = {lbl: [] for lbl in all_quotas}
    for row, pred in zip(pool, preds, strict=True):
        lbl = row["raw_label"]
        pred_lbl = pred.label
        conf = float(pred.prob)
        score = (2.0 + conf) if pred_lbl != lbl else (1.0 - conf)
        row["model_pred"] = pred_lbl
        row["model_score"] = round(conf, 4)
        by_lbl_scored[lbl].append((score, row))

    shards_public: dict[str, list[dict[str, Any]]] = {sh: [] for sh in shard_cands}
    private_meta: dict[str, dict[str, Any]] = {}
    seen_texts: set[str] = set(prior_seen)
    idx = 0
    per_lbl_stats: dict[str, dict[str, int]] = {}

    for lbl, quota in all_quotas.items():
        target_shards = label_to_shards[lbl]
        cands = label_to_cands[lbl]
        items = by_lbl_scored[lbl]
        items.sort(key=lambda x: x[0], reverse=True)
        taken = 0
        disagreed = 0
        for _, row in items:
            if taken >= quota:
                break
            txt = row["text"]
            k = txt.casefold()
            if k in seen_texts or decontam.is_contaminated(txt):
                continue
            seen_texts.add(k)
            rid = f"w1_{idx:05d}"
            idx += 1
            # Round-robin across shards assigned to this cluster so each shard hits exact 4,000 balance
            sh = target_shards[taken % len(target_shards)]
            shards_public[sh].append({"id": rid, "candidates": cands, "text": txt})
            private_meta[rid] = {
                "kind": "audit",
                "shard": sh,
                "raw_label": row["raw_label"],
                "src": row["src"],
                "model_pred": row["model_pred"],
                "model_score": row["model_score"],
                "text": txt,
            }
            if row["model_pred"] != row["raw_label"]:
                disagreed += 1
            taken += 1
        per_lbl_stats[lbl] = {"picked": taken, "quota": quota, "disagreed": disagreed}

    # Inject 10 hidden unambiguous canaries per shard (150 total)
    c_idx = 0
    for sh, (bank_name, offset) in sorted(SHARD_TO_CANARY_BANK.items()):
        cands = shard_cands[sh]
        bank = CANARY_BANKS[bank_name][offset : offset + 10]
        assert len(bank) == 10, f"Canary slice for {sh} has {len(bank)} != 10"
        for txt, gold in bank:
            rid = f"w1_{idx:05d}"
            idx += 1
            c_idx += 1
            shards_public[sh].append({"id": rid, "candidates": cands, "text": txt})
            private_meta[rid] = {
                "kind": "canary",
                "shard": sh,
                "gold_label": gold,
                "text": txt,
            }
        rng.shuffle(shards_public[sh])

    in_dir = wave_dir / "in"
    out_dir = wave_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    for sh, rows in sorted(shards_public.items()):
        body = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n"
        (in_dir / f"{sh}.jsonl").write_text(body, encoding="utf-8")
    (in_dir / "valid_labels.json").write_text(json.dumps(list(V1_LABELS_ORDERED), indent=2), encoding="utf-8")
    (wave_dir / "verify.py").write_text(VERIFY_WAVE1_PY, encoding="utf-8")

    private_root.mkdir(parents=True, exist_ok=True)
    (private_root / "wave1_private_manifest.json").write_text(
        json.dumps(private_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    total_disagreed = sum(v["disagreed"] for v in per_lbl_stats.values())
    print(
        f"  [Wave 1] Ready: {len(shards_public)} shards, {sum(len(v) for v in shards_public.values()):,} rows "
        f"(incl. {c_idx} hidden canaries, {total_disagreed:,} model-disagreed crawl rows)",
        flush=True,
    )
    return {
        "shards": {k: len(v) for k, v in sorted(shards_public.items())},
        "canaries": c_idx,
        "total_disagreed": total_disagreed,
        "by_label": per_lbl_stats,
    }


def _write_spec_wave(
    wave_dir: Path,
    spec: dict[str, Any],
    *,
    prior_hashes: list[str] | None = None,
) -> dict[str, Any]:
    in_dir = wave_dir / "in"
    out_dir = wave_dir / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)
    (in_dir / "spec.json").write_text(json.dumps(spec, indent=2, ensure_ascii=False), encoding="utf-8")
    (in_dir / "valid_labels.json").write_text(json.dumps(list(V1_LABELS_ORDERED), indent=2), encoding="utf-8")
    if prior_hashes is not None:
        (in_dir / "prior_hashes.json").write_text(json.dumps(prior_hashes), encoding="utf-8")
    (wave_dir / "verify.py").write_text(VERIFY_SPEC_WAVE_PY, encoding="utf-8")
    return {
        "wave": spec["wave"],
        "shards": len(spec["shards"]),
        "total_target": spec["total_target"],
        "prior_dedup_hashes": len(prior_hashes) if prior_hashes is not None else 0,
    }


def build_all_waves(
    work_root: Path = DEFAULT_WORK_ROOT,
    private_root: Path = DEFAULT_PRIVATE_ROOT,
    *,
    train_path: Path = TRAIN_V5_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    seed: int = 20261223,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)

    # Sanity-check exact shard sums before writing anything
    for name, spec in (
        ("wave2", WAVE2_SPEC),
        ("wave3", WAVE3_SPEC),
        ("wave4", WAVE4_SPEC),
        ("wave5", WAVE5_SPEC),
        ("wave6", WAVE6_SPEC),
    ):
        for sh, cfg in spec["shards"].items():
            s_lbl = sum(cfg["label_targets"].values())
            assert s_lbl == cfg["target_rows"], f"{name}/{sh}: label sum {s_lbl} != target {cfg['target_rows']}"
        s_tot = sum(cfg["target_rows"] for cfg in spec["shards"].values())
        assert s_tot == spec["total_target"], f"{name}: total {s_tot} != {spec['total_target']}"

    print("[1/3] Loading DecontamIndex v2 and prior v0.2-v0.4 dedup hashes...", flush=True)
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)
    prior_rom_hashes = _load_zst_texts(PRIOR_ROM_PATHS)
    prior_lex_hashes = _load_zst_texts((PRIOR_LEX_V04_PATH,))
    print(f"  Loaded {len(prior_rom_hashes):,} prior rom hashes + {len(prior_lex_hashes):,} prior lex hashes", flush=True)

    print("[2/3] Building Wave 1 (15 shards, 60,150 rows incl. 150 hidden canaries)...", flush=True)
    w1_meta = _build_wave1_audit(
        work_root / "wave1",
        private_root,
        train_path=train_path,
        model_path=model_path,
        decontam=decontam,
        rng=rng,
    )

    print("[3/3] Writing Waves 2..6 local directories, specs, dedup lists, and verify.py...", flush=True)
    w2_meta = _write_spec_wave(work_root / "wave2", WAVE2_SPEC, prior_hashes=prior_rom_hashes)
    w3_meta = _write_spec_wave(work_root / "wave3", WAVE3_SPEC, prior_hashes=prior_lex_hashes)
    w4_meta = _write_spec_wave(work_root / "wave4", WAVE4_SPEC)
    w5_meta = _write_spec_wave(work_root / "wave5", WAVE5_SPEC)
    w6_meta = _write_spec_wave(work_root / "wave6", WAVE6_SPEC)

    summary = {
        "work_root": str(work_root),
        "private_root": str(private_root),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_shards": (
            len(w1_meta["shards"])
            + w2_meta["shards"]
            + w3_meta["shards"]
            + w4_meta["shards"]
            + w5_meta["shards"]
            + w6_meta["shards"]
        ),
        "total_target_rows": (
            sum(w1_meta["shards"].values())
            + w2_meta["total_target"]
            + w3_meta["total_target"]
            + w4_meta["total_target"]
            + w5_meta["total_target"]
            + w6_meta["total_target"]
        ),
        "wave1": w1_meta,
        "wave2": w2_meta,
        "wave3": w3_meta,
        "wave4": w4_meta,
        "wave5": w5_meta,
        "wave6": w6_meta,
    }
    (private_root / "WAVES_MANIFEST_V05.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Done in {summary['elapsed_sec']}s! Built 6 local waves ({summary['total_shards']} shards, "
        f"{summary['total_target_rows']:,} target rows) under {work_root}",
        flush=True,
    )
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Build 6 local-disk Gemini Work v0.5.0 Waves.")
    ap.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    ap.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    args = ap.parse_args()
    build_all_waves(args.work_root, args.private_root)


if __name__ == "__main__":
    main()

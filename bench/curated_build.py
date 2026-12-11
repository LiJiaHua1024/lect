"""Curated challenge dataset builder for LectBench (CC0-1.0, authored for LectBench).

Covers critical blind spots underrepresented in existing public LID benchmarks:
- T4_romanized: informal keyboard romanizations for Chinese (toneless pinyin with
  spacing variants and v->u), Japanese (Hepburn/Kunrei/dropped long vowels),
  Korean, Russian, Arabic (Arabizi with numerals), Greek (Greeklish), Persian
  (Finglish), Thai, Ukrainian, and Hinglish/Urdu chat.
- T5_orthography: Asian close varieties (Simplified/Traditional Chinese,
  Cantonese, Indonesian/Malay) and diacritic-stripped Latin orthographies
  (Vietnamese without tones, French/German/Spanish/Turkish/Polish/Czech).
- T6_mixed: matrix-language sentences with loanwords/quotes & bilingual code-switching.
- T7_noise: code snippets, logs/URLs/paths/JSON, emoji/symbols/gibberish, and
  ambiguous cross-lingual homographs / universal abbreviations.
- T8_prior: caller-prior / candidate-subset disambiguation cases.
"""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any

from bench.schema import CANARY_STRING, Sample, write_jsonl_zst

# ---------------------------------------------------------------------------
# T4: Informal Keyboard Romanizations (Real-style chat & daily utterances)
# ---------------------------------------------------------------------------

ZHO_LATN_STANDARD: list[str] = [
    "ni zai gan ma",
    "wo zai lu shang ma shang dao",
    "ni jin tian chi le ma",
    "deng wo yi xia wo huan zai kai hui",
    "zhe ge wen ti zen me jie jue",
    "ming tian zao shang ba dian jian",
    "wo gang dao jia ni ne",
    "bie zhao ji man man lai",
    "ta men shuo xia zhou cai fa bu",
    "zhe jia dian de mian tiao hen hao chi",
    "wo wang ji dai yao shi le",
    "jin tian tian qi zhen bu cuo",
    "ni neng bang wo kan yi xia ma",
    "mei guan xi xia ci zhu yi jiu hao",
    "zhe ge fang an kan qi lai hen kao pu",
    "wo men zhong wu yi qi chi fan ba",
    "tai wan le kuai dian shui jiao ba",
    "ni mai le na ge ban ben",
    "wo jue de zhe yang xie geng qing chu",
    "zuo tian wan shang xia le hen da de yu",
    "ni zhi dao zhe ge ci shi shen me yi si ma",
    "xian zai lu shang you dian du che",
    "wo ba wen jian fa dao ni you xiang le",
    "zhe ci kao shi bi shang ci nan duo le",
    "xi huan jiu mai bie you yu",
    "ni shi bu shi ji cuo shi jian le",
    "hao jiu bu jian zui jin zen me yang",
    "wo xian qu xi ge zao deng hui er liao",
    "zhe ge bug wo zhao le ban tian",
    "ni you kong de shi hou hui wo xiao xi",
    "bu yong ke qi ju shou zhi lao",
    "wo men ke yi xian shi yi xia di yi ge",
    "kan bu dong zhe duan dai ma zai xie shen me",
    "shang ci ni tui jian de na ben shu hen hao kan",
    "wo zheng zai xie bao gao wan dian gei ni",
    "zhe ge jia ge you dian gui le",
    "ni zai na li wo guo qu zhao ni",
    "ting qi lai bu cuo jiu zhe me ding le",
    "wo jin tian te bie lei xiang zao dian xiu xi",
    "bie wang le gei shou ji chong dian",
    # Short 1-3 word daily pinyin chats (hard short-text romanization)
    "zen me le",
    "bu zhi dao",
    "hao de",
    "mei wen ti",
    "kuai dian",
    "zhen de ma",
    "suan le ba",
    "bie ji",
    "deng yi xia",
    "shen me gui",
    "bu ke neng",
    "tai nan le",
    "zou ba",
    "wo lai le",
    "xie xie",
    "dui bu qi",
    "wan an",
    "zao an",
    "mei shi",
    "jiu zhe yang",
    "tai bang le",
    "wo qu le",
    "kan kan",
    "shi de",
    "bu yong le",
    "zai jian",
    "you kong ma",
    "chi fan le ma",
    "qu na li",
    "hen hao",
]

ZHO_LATN_COMPACT_AND_V: list[str] = [
    "nizaiganma",
    "wobuzhidao",
    "dengwoyixia",
    "xiexieni",
    "meiguanxi",
    "zaoshanghao",
    "wanan haomeng",
    "kuaidianlai",
    "wogangdaojia",
    "zhendema",
    "buhuiba",
    "taikuale",
    "henhaochi",
    "nishishui",
    "zenmele",
    "meishimeishi",
    "suibianba",
    "buyongle",
    "haode shoudao",
    "mashangdao",
    "nv hai zi hen li hai",
    "wo xiang qu lv xing",
    "lv cha bi hong cha qing dan",
    "ta chuan le yi tiao lv se qun zi",
    "nvren dou xi huan zhe ge",
    "zhe ge lv guan huan jing bu cuo",
    "ni qu guo na ge lv you jing dian ma",
    "lv shi shuo zhe ge he tong mei wen ti",
    "nv peng you sheng ri mai shen me hao",
    "xiao nv hai pao de hen kuai",
    "mingtian 9 dian kaihui bie chidao",
    "wo xianzai zai ditie shang xinhao buhao",
    "jintian zhenshi taisui le",
    "ni keyi bangwo gaiyixia ma",
    "wode diannao you ka si le",
    "zhege shuju youdian wenti",
    "zaishuo ba xian chifan",
    "buxingle wo kunsi le",
    "ganggang nali zenme naome chao",
    "woyijing ba daima tishangqu le",
]

JPN_LATN_SAMPLES: list[str] = [
    "chotto matte kudasai",
    "arigatou gozaimasu",
    "ohayou gozaimasu",
    "otsukaresama deshita",
    "kyou wa ii tenki desu ne",
    "konbanwa ogenki desu ka",
    "sumimasen mou ichido onegaishimasu",
    "yoroshiku onegaishimasu",
    "daijoubu desu ka",
    "hontou ni arigatou",
    "sore wa chigau to omoimasu",
    "ima kara ie ni kaerimasu",
    "ashita no yotei wa nan desu ka",
    "mou sukoshi dake matte te",
    "kore wa totemo oishii desu",
    "douitashimashite ki ni shinaide",
    "wakaranai koto ga attara kiite ne",
    "ki wo tsukete kaette kudasai",
    "mata ashita aimashou",
    "gomen nasai osoku narimashita",
    "tadaima kaerimashita",
    "okaerinasai gohan dekiteru yo",
    "itadakimasu kyou no ryouri sugoi",
    "gochisousama deshita",
    "arigato tasukatta yo",
    "ohayo kyou mo ganbarou",
    "maji de yabayoi kore",
    "hontoni sou omou no",
    "nandemo ii yo kimi ni makaseru",
    "wakatta sugu yarimasu",
    "daijoubu dayo shinpai shinaide",
    "yatta ne omedetou",
    "chottomatte ima isogashii",
    "arigatougozaimasu",
    "yoroshikuonegaishimasu",
    "wakarimasen mou sukoshi setsumei shite",
    "denwa shita kedo denakatta",
    "densha ga okurete imasu",
    "kono eiga meccha omoshirokatta",
    "tsugi no eki de orimasu",
    "nihongo no benkyou wa tanoshii",
    "sorosoro neru jikan da ne",
    "oyasuminasai ii yume wo",
    "nani tabetai ramen ni shiyou ka",
    "koko wa doko desu ka",
    "zenzen daijoubu desu",
    "sugoi jan yoku dekita ne",
    "ima doko ni iru no",
    "sore ii ne sansei desu",
    "ashita wa ame ga furu rashii yo",
    # Short 1-3 word romaji utterances
    "chotto matte",
    "arigato",
    "ohayo",
    "maji de",
    "hontou ni",
    "daijoubu",
    "wakatta",
    "gomen ne",
    "sumimasen",
    "otsukare",
    "yabai ne",
    "sugoi ne",
    "nani kore",
    "uso desho",
    "ikimashou",
    "mata ne",
    "oyasumi",
    "tadaima",
    "okaeri",
    "itterasshai",
    "ittekimasu",
    "ganbatte",
    "omedetou",
    "tanoshii",
    "oishii ne",
    "samui ne",
    "atsui yo",
    "nemui na",
    "tsukareta",
    "shiranai yo",
]

KOR_LATN_SAMPLES: list[str] = [
    "annyeonghaseyo jal jinaesseoyo",
    "gamsahamnida jeongmal gomapseumnida",
    "joesonghamnida jom neujeosseoyo",
    "gwaenchanayo geokjeonghaji maseyo",
    "bap meogeosseoyo mwo meogeullae",
    "jigeum eodiya ppalli wa",
    "oneul nalssi jeongmal jota",
    "neomu masisseoyo tto ogo sipeo",
    "mianhae naega jalmot haesseo",
    "arasseo naeil dasi yeollakhalge",
    "molla nado jal moreugesseo",
    "jal ja joheun kkum kkwo",
    "uri naeil myeotsie mannalkka",
    "jinjja daebakida neomu meosjyeo",
    "eotteoke haeya halji moreugesseo",
    "jogeumman gidaryeo juseyo",
    "igeo mwoyeyo eolmayeyo",
    "oneul harudo sugohasyeosseoyo",
    "jeo jigeum jibe gago isseoyo",
    "hoksi sigan isseuseyo",
    "neomu pigonhaeseo iljjik jaryeogo",
    "hanguk eumsik jeongmal joahaeyo",
    "saranghae hangsang gomawo",
    "dasi hanbeon malhae juseyo",
    "yeogi jeongmal yeppeuda",
    "museun il isseosseoyo",
    "naeireun biga ondaeyo",
    "gachi yeonghwa boreo galkka",
    "jal meokgesseumnida",
    "annyonghi gyeseyo tto bwaeyo",
    # Short Korean romanization
    "annyeong",
    "gomawo",
    "mianhae",
    "gwaenchana",
    "jinjja",
    "daebak",
    "arasseo",
    "molla",
    "ppalli wa",
    "jal ja",
    "bap meogeosseo",
    "jeongmal",
    "neomu jota",
    "eodiya",
    "mwohae",
    "hwaiting",
    "sugo haesseo",
    "tto bwa",
    "jal gasseo",
    "baegopa",
]

RUS_LATN_SAMPLES: list[str] = [
    "privet kak dela chto novogo",
    "spasibo bolshoe za pomoshch",
    "dobroe utro horoshego dnya",
    "ya ne znayu gde eto nahoditsya",
    "podozhdi nemnogo ya skoro budu",
    "izvini pozhaluysta ya opozdal",
    "davai vstretimsya zavtra vecherom",
    "vse horosho ne volnuisya",
    "chto sluchilos pochemu ty molchish",
    "eto ochen interesnaya ideya",
    "spokoinoy nochi sladkih snov",
    "kak tebya zovut otkuda ty",
    "skolko seychas vremeni",
    "pomogi mne pozhaluysta s etim",
    "ya uzhe edu domoy na metro",
    "segodnya na ulitse ochen holodno",
    "ty uzhe poel ili eshche net",
    "ya tebe pozvonyu cherez desyat minut",
    "konechno bez problem sdelayu",
    "ladno poka do zavtra",
    "mnogo raboty segodnya ustal",
    "gde mozhno kupit kofe ryadom",
    "ya ne ponyal povtori eshche raz",
    "eto byla otlichnaya poezdka",
    "skoro nachnetsya dozhd vozmi zont",
    "u menya net vremeni seychas",
    "priyatnogo appetita vsem",
    "s dnem rozhdeniya zhelayu schastya",
    "ty smotrel etot novyi film",
    "vse gotovo mozhno zapuskat",
    # Short Russian translit
    "privet",
    "spasibo",
    "poka",
    "horosho",
    "ladno",
    "izvini",
    "konechno",
    "podozhdi",
    "ne znayu",
    "kak dela",
    "chto eto",
    "gde ty",
    "ya tut",
    "skoro budu",
    "vse ok",
    "davai",
    "molodets",
    "otlichno",
    "ponyatno",
    "udachi",
]

ARA_LATN_SAMPLES: list[str] = [
    "salam alaykum kif el 7al",
    "marhaba kifak ya sadiqi",
    "shukran jazilan 3ala mosa3adtak",
    "inshallah neshofak bukra",
    "yalla bina net7arak dilwa2ti",
    "ana ta3ban shwaya el youm",
    "mabrook ya habibi 3ala el naja7",
    "ma3lesh kol shay biyeegi bwa2to",
    "wallah ma a3ref shu sar",
    "el hamdulillah kol shay tamam",
    "sabah el kheir kif asba7t",
    "masa el nour ahlan wa sahlan",
    "fein enta dilwa2ti ana mestaneek",
    "shoo akhbarak weinak min zaman",
    "7abibi teslam edak",
    "mafi mushkila la te2la2",
    "ana raye7 el beit ba3d el shoghol",
    "la shukran 3ala wajib",
    "mumkin tsa3edni fi hada el mawdoo3",
    "el jaw 7ar kteer el yom",
    "keef el 3a2ila inshallah bkheir",
    "baddi ashrob ahwa ma3ak",
    "mashallah shoghol momtaz gedan",
    "estanna shwaya ana gay fi el taree2",
    "tisba7 3ala kheir ashofak ghadan",
    "ya reit kount ma3akom embara7",
    "khalas fahimt el fikra tamam",
    "wein el mat3am el qareeb min hona",
    "3afwan ma sma3tak mnee7",
    "kol sana w enta tayeb",
]

HIN_LATN_SAMPLES: list[str] = [
    "kya haal hai bhai sab theek",
    "main abhi ghar pahuncha hoon",
    "thoda ruk jao bas paanch minute",
    "aaj mausam bahut accha hai",
    "tumne khana kha liya kya",
    "kal subah das baje milte hain",
    "mujhe samajh nahi aa raha",
    "koi baat nahi phir kabhi kar lenge",
    "bahut shukriya madad ke liye",
    "yeh kaam aaj hi khatam karna hai",
    "kahan ho tum itni der kyun lag rahi",
    "chalo chai peene chalte hain",
    "mera phone charge nahi hai abhi",
    "sab kuch taiyaar hai shuru karte hain",
    "aap kaise hain ghar mein sab theek",
    "mujhe thodi neend aa rahi hai",
    "yeh film sach mein bahut badhiya thi",
    "raste mein bahut traffic laga hua hai",
    "kripya dobara bata dijiye",
    "accha theek hai baad mein baat karte hain",
]

ELL_LATN_SAMPLES: list[str] = [
    "kalimera ti kaneis simera",
    "efxaristo poly gia tin voitheia",
    "pou eisai twra se perimeno",
    "den xero ti egine xtes",
    "ola kala min anisixeis",
    "tha ta poume avrio to proi",
    "signomi pou argisa ligo",
    "kalispera pos perases simera",
    "thelo enan kafe parakalo",
    "kalinixta oneira glika",
    "ti ora tha xekinisoume",
    "einai poli wraia mera simera",
    "boreis na mou steileis to arxeio",
    "den exo xrono twra tha se paro argotera",
    "xronia polla na ta ekatostiseis",
]

FAS_LATN_SAMPLES: list[str] = [
    "salam chetori khubi",
    "mamnoon az komaket doostam",
    "man alan daram miram khooneh",
    "ye daghighe sabr kon alan miam",
    "emrooz hava kheili khoobe",
    "farda sobh saat noh mibinamet",
    "bebakhshid ke dir residam",
    "nemidoonam chi shode inja",
    "hich moshkeli nist negaran nabash",
    "shab bekheir khab haye khoob bebini",
    "ghaza khordi ya hanooz na",
    "in ketab kheili jaleb bood",
    "lotfan yek bar dige begoo",
    "kheili khaste am mikham esterahat konam",
    "baad zang mizanam behet",
]

THA_LATN_SAMPLES: list[str] = [
    "sawasdee krub sabai dee mai",
    "khob khun mak krub thi chuay",
    "gin khao reu yang wan nee",
    "raw sak kru na kamlang pai",
    "mai pen rai krub mai tong huang",
    "wan nee a-kat ron mak loei",
    "khor thod na thi ma sai",
    "khun yoo tee nai ton nee",
    "phom mai khao jai chuay athibai eek krang",
    "jer gan prung nee ton chao na",
    "ahan tee nee aroy mak",
    "faan dee na krub",
    "bai tiew gan mai wan yud nee",
    "rao pai gin kafae gan ther",
    "rak na krub doolae tua eng duay",
]

UKR_LATN_SAMPLES: list[str] = [
    "pryvit yak spravy shcho novoho",
    "dyakuyu duzhe za dopomohu",
    "dobroho ranku harnoho dnya",
    "ya ne znayu de tse znakhodytsya",
    "zachekai trokhy ya skoro budu",
    "vybach bud laska ya zapiznyvsya",
    "davai zustrinemosya zavtra uvecheri",
    "vse dobre ne khvylyuisya",
    "tse duzhe tsikava ideya",
    "nadobranich solodkykh sniv",
    "skilky zaraz chasu",
    "dopomozhy meni bud laska z tsym",
    "sohodni na vulytsi duzhe kholodno",
    "ya tobi podzvonyu za desyat khvylyn",
    "harnoho vechora do zustrichi",
]

# ---------------------------------------------------------------------------
# T5 supplement: Asian close varieties & diacritic-stripped orthographies
# ---------------------------------------------------------------------------

VIE_NODIAC_SAMPLES: list[str] = [
    "ban an com chua hom nay an gi",
    "cam on ban rat nhieu vi da giup do",
    "khong co gi dau dung ngai",
    "doi minh mot chut minh dang tren duong den",
    "hom nay troi dep qua di choi khong",
    "xin loi minh den muon mot ty",
    "hen gap lai ban vao ngay mai nhe",
    "ban dang o dau vay goi dien khong nghe may",
    "toi khong hieu doan nay lam ban giai thich lai duoc khong",
    "chuc ban ngu ngon mo dep nhe",
    "cong viec hom nay nhieu qua met roi",
    "quan pho o goc duong kia ngon lam",
    "gui cho minh file bao cao qua email nhe",
    "cuoi tuan nay ban co ranh khong",
    "duong gio nay dang tac lam di cham thoi",
    "minh vua ve den nha xong",
    "chuc mung sinh nhat ban nhe",
    "cai nay gia bao nhieu tien vay",
    "ngay mai troi co mua khong nhi",
    "cam on anh nhieu em nhan duoc roi",
    "chao buoi sang ca nha",
    "khong sao dau lan sau chu y hon la duoc",
    "ban co biet quan ca phe nao yen tinh quanh day khong",
    "toi dang ban hop chut nua goi lai sau",
    "hay qua de minh thu lam theo cach nay",
]

ZHO_HANS_CLOSE: list[str] = [
    "今天下午的会议改到三点半在二楼会议室举行。",
    "请你把最新版本的配置文件发给我核对一下。",
    "这个软件在电脑上运行非常流畅，内存占用也很低。",
    "地铁站出口右转走两百米就能看到那家书店。",
    "我们计划下个月去杭州和苏州玩几天。",
    "网络信号不太稳定，视频通话总是卡顿。",
    "这份合同里的条款还需要法务同事再确认一遍。",
    "手机电量快耗尽了，附近有共享充电宝吗？",
    "昨晚下了一场大雪，早起出门路面有点打滑。",
    "系统更新之后界面变得更简洁了。",
    "请先备份重要数据，再执行磁盘清理操作。",
    "他在图书馆里找了一整天，终于查到了原始文献。",
    "这家餐馆的招牌菜味道很正宗，价格也实惠。",
    "程序编译通过了，但单元测试还有两个用例失败。",
    "你明天几点坐高铁出发？需要我去车站接你吗？",
]

ZHO_HANT_CLOSE: list[str] = [
    "今天下午的會議改到三點半在二樓會議室舉行。",
    "請你把最新版本的設定檔傳給我核對一下。",
    "這個軟體在電腦上執行非常流暢，記憶體佔用也很低。",
    "捷運站出口右轉走兩百公尺就能看到那家書店。",
    "我們計畫下個月去臺北和花蓮玩幾天。",
    "網路訊號不太穩定，視訊通話總是卡頓。",
    "這份合約裡的條款還需要法務同事再確認一遍。",
    "手機電量快耗盡了，附近有行動電源可以借嗎？",
    "昨晚下了一場大雨，早起出門路面有點濕滑。",
    "系統更新之後介面變得更簡潔了。",
    "請先備份重要資料，再執行硬碟清理動作。",
    "他在圖書館裡找了一整天，終於查到了原始文獻。",
    "這家餐廳的招牌菜味道很道地，價格也實惠。",
    "程式編譯通過了，但單元測試還有兩個案例失敗。",
    "你明天幾點搭高鐵出發？需要我去車站接你嗎？",
]

YUE_HANT_CLOSE: list[str] = [
    "你今日食咗飯未呀？一陣一齊去飲茶啦。",
    "唔該晒你幫我睇下呢份文件有冇寫錯字。",
    "出面落緊好大雨，記得帶把遮先好出門口。",
    "呢間茶餐廳嘅奶茶同菠蘿油真係好好味。",
    "我仲喺地鐵站等緊車，可能要遲十分鐘先到。",
    "唔好意思呀，頭先開緊會聽唔到你電話。",
    "呢部新手機個影相效果真係幾唔錯喎。",
    "聽日放假你想去邊度行下呀？",
    "做嘢做到好攰，返到屋企想即刻沖涼瞓覺。",
    "你講慢啲得唔得，我聽唔係好清楚。",
    "佢哋話下個禮拜先會公佈最終結果。",
    "冇問題呀，呢啲小事交俾我搞掂就得。",
    "呢個軟件裝完之後開唔到，唔知係咪撞咗系統。",
    "快啲行啦，再唔行就趕唔切尾班車㗎喇。",
    "多謝大家一直以來嘅支持同鼓勵。",
]

IND_VS_ZSM: list[tuple[str, str]] = [
    ("ind_Latn", "Saya sedang menunggu kereta di stasiun, nanti saya kabari lagi ya."),
    ("ind_Latn", "Tolong kirimkan berkas laporan itu lewat surel sebelum jam lima sore."),
    ("ind_Latn", "Hari ini macet sekali di jalan tol menuju bandara."),
    ("ind_Latn", "Rumah sakit itu buka dua puluh empat jam setiap hari."),
    ("ind_Latn", "Kami akan berlibur ke Yogyakarta minggu depan bersama keluarga."),
    ("ind_Latn", "Apakah kamu sudah makan siang di kantor hari ini?"),
    ("ind_Latn", "Harga bensin dan kebutuhan pokok naik cukup tinggi bulan ini."),
    ("ind_Latn", "Jangan lupa bawa payung karena cuaca mendung sejak pagi."),
    ("ind_Latn", "Aplikasi ini sangat mudah digunakan di ponsel pintar."),
    ("ind_Latn", "Pemerintah daerah memperbaiki jalan raya yang rusak parah."),
    ("zsm_Latn", "Saya sedang menunggu kereta api di stesen, nanti saya beritahu semula ya."),
    ("zsm_Latn", "Sila hantarkan fail laporan itu melalui e-mel sebelum pukul lima petang."),
    ("zsm_Latn", "Hari ini jalan raya ke lapangan terbang sangat sesak."),
    ("zsm_Latn", "Hospital itu beroperasi dua puluh empat jam setiap hari."),
    ("zsm_Latn", "Kami akan bercuti ke Pulau Pinang minggu hadapan bersama keluarga."),
    ("zsm_Latn", "Adakah awak sudah makan tengah hari di pejabat hari ini?"),
    ("zsm_Latn", "Harga petrol dan barangan keperluan meningkat agak tinggi bulan ini."),
    ("zsm_Latn", "Jangan lupa bawa payung kerana cuaca mendung sejak pagi tadi."),
    ("zsm_Latn", "Perisian ini amat mudah digunakan pada telefon bimbit."),
    ("zsm_Latn", "Kerajaan negeri sedang membaiki lebuh raya yang rosak teruk."),
]

EUROPEAN_WITH_DIACRITICS: list[tuple[str, str]] = [
    ("fra_Latn", "Où es-tu allé hier soir ? Je t'ai attendu près du café."),
    ("fra_Latn", "C'est vraiment une excellente idée, félicitations à toute l'équipe."),
    ("fra_Latn", "Il fait très chaud cet été, n'oublie pas de boire assez d'eau."),
    ("fra_Latn", "Désolé pour le retard, j'étais coincé dans les embouteillages."),
    ("fra_Latn", "À bientôt, j'espère qu'on se reverra très vite à Montréal."),
    ("deu_Latn", "Könntest du mir bitte kurz erklären, wie diese Lösung funktioniert?"),
    ("deu_Latn", "Wir treffen uns morgen früh um acht Uhr am Hauptbahnhof."),
    ("deu_Latn", "Das Wetter war gestern wunderschön, aber heute regnet es ständig."),
    ("deu_Latn", "Vielen Dank für deine schnelle Rückmeldung und Unterstützung."),
    ("deu_Latn", "Ich muss noch einige Änderungen prüfen, bevor ich es abschicke."),
    ("spa_Latn", "¿Cómo estás hoy? Todavía no he recibido tu correo electrónico."),
    ("spa_Latn", "Mañana por la mañana salimos temprano hacia la estación de tren."),
    ("spa_Latn", "Qué lástima que no pudieras venir a la reunión del miércoles."),
    ("spa_Latn", "Esta canción me trae muy buenos recuerdos de aquella época."),
    ("spa_Latn", "Necesitamos revisar el código antes de publicar la próxima versión."),
    ("tur_Latn", "Günaydın, bugün toplantı saat kaçta başlıyor biliyor musun?"),
    ("tur_Latn", "Yardımın için çok teşekkür ederim, gerçekten işimi çok kolaylaştırdı."),
    ("tur_Latn", "Akşam dışarıda yemek yiyelim mi, güzel bir yer biliyorum."),
    ("tur_Latn", "Şimdi yoldayım, biraz trafik var ama on dakikaya oradayım."),
    ("tur_Latn", "Hava oldukça soğuk, dışarı çıkarken kalın bir şeyler giy."),
    ("pol_Latn", "Cześć, czy możesz mi wysłać ten plik jeszcze dzisiaj wieczorem?"),
    ("pol_Latn", "Dziękuję bardzo za szybką odpowiedź i pomoc w rozwiązaniu błędu."),
    ("pol_Latn", "Jutro rano wyjeżdżam w podróż służbową do Krakowa."),
    ("pol_Latn", "Przepraszam za spóźnienie, pociąg miał dzisiaj spore opóźnienie."),
    ("pol_Latn", "Świetna robota, wszystko działa dokładnie tak jak oczekiwaliśmy."),
    ("ces_Latn", "Ahoj, mohl bys mi prosím poslat tu prezentaci před obědem?"),
    ("ces_Latn", "Děkuji moc za rychlou odpověď, zítra se na to ještě podívám."),
    ("ces_Latn", "Počasí je dnes příšerné, celý den prší a fouká vítr."),
    ("ces_Latn", "Promiň za zpoždění, uvízl jsem v dopravní zácpě v centru."),
    ("ces_Latn", "Skvělá práce, všechno běží rychleji než v předchozí verzi."),
]


def _strip_diacritics(text: str) -> str:
    # Handle special letters that do not decompose via NFD
    table = str.maketrans(
        {
            "ß": "ss",
            "ẞ": "SS",
            "ı": "i",
            "İ": "I",
            "ł": "l",
            "Ł": "L",
            "đ": "d",
            "Đ": "D",
            "ø": "o",
            "Ø": "O",
            "æ": "ae",
            "Æ": "AE",
            "œ": "oe",
            "Œ": "OE",
        }
    )
    s = text.translate(table)
    decomposed = unicodedata.normalize("NFD", s)
    return "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")


# ---------------------------------------------------------------------------
# T6: Loanwords / Quotes (Matrix Language) & Code-Switching
# ---------------------------------------------------------------------------

LOANWORD_MATRIX_SAMPLES: list[tuple[str, str]] = [
    ("eng_Latn", "A tsunami warning was issued immediately after the coastal earthquake."),
    ("eng_Latn", "He literally yelled omae wa mou shindeiru in voice chat and left."),
    ("eng_Latn", "She typed ni zai gan ma and then went offline for three hours."),
    ("eng_Latn", "Let's grab ramen, gyoza, and tofu at that izakaya near the station."),
    ("eng_Latn", "The sudden coup d'etat threw the entire region into chaos."),
    ("eng_Latn", "I had a strange sense of deja vu walking past that cafe."),
    ("eng_Latn", "Wait, why did my teammate just spam kusa and wwww after losing?"),
    ("eng_Latn", "They ordered dim sum, kung pao chicken, and oolong tea for lunch."),
    ("eng_Latn", "Our startup reached a true zeitgeist moment with that schadenfreude meme."),
    ("eng_Latn", "The karaoke bar plays old anime openings until two in the morning."),
    ("eng_Latn", "She added jalapeno, cilantro, and guacamole on top of the burrito."),
    ("eng_Latn", "Someone replied shukran habibi under the English tutorial video."),
    ("eng_Latn", "The origami workshop also taught basic bonsai pruning techniques."),
    ("eng_Latn", "My friend keeps saying chotto matte whenever I rush him in game."),
    ("eng_Latn", "Even without a formal RSVP, the fiesta turned out to be a huge hit."),
    ("zho_Hans", "我把那个 Python script 跑了一遍，发现 benchmark 的 latency 降了一半。"),
    ("zho_Hans", "帮我看下这个 PR 的 CI 为什么 fail 了，日志里报了个 timeout。"),
    ("zho_Hans", "明天下午三点有个 design review，记得把 slides 和 demo 准备好。"),
    ("zho_Hans", "这个模型量化成 INT8 之后在 CPU 上的 throughput 非常稳。"),
    ("zho_Hans", "他在群里发了句 gg wp 然后就直接退出房间了。"),
    ("zho_Hans", "我已经把 docker image 推到 registry 上了，可以直接 deploy。"),
    ("zho_Hans", "最近这个 framework 的 breaking change 太多，升级成本太高。"),
    ("zho_Hans", "记得在本地先跑一遍 pytest 和 ruff，确认没 warning 再提交。"),
    ("zho_Hans", "这篇 paper 的 ablation study 做得很扎实，baseline 选得也公平。"),
    ("zho_Hans", "客户端升级后出现 OOM，怀疑是 WebView cache 没有及时释放。"),
    ("jpn_Jpan", "このアプリはバグが多いので早急にfixしてほしいです。"),
    ("jpn_Jpan", "明日のmeetingは10時からZoomでお願いします。"),
    ("jpn_Jpan", "Pythonの環境構築でdependency conflictが出て困っています。"),
    ("jpn_Jpan", "新しいUIのdesignレビューは来週のsprintに回しましょう。"),
    ("jpn_Jpan", "昨日の配信めちゃくちゃ面白かった、マジで神回だったわ。"),
    ("kor_Hang", "오늘 오후에 design review 미팅 있어서 slide 정리 중이야."),
    ("kor_Hang", "이 PR에 unit test 케이스 몇 개만 추가해서 다시 push 해줘."),
    ("kor_Hang", "서버에서 timeout 에러가 계속 떠서 log 확인하고 있어."),
    ("deu_Latn", "Wir müssen diesen Bug vor dem Release unbedingt noch im Backend fixen."),
    ("deu_Latn", "Kannst du mir kurz das Feedback zum neuen Feature im Slack schicken?"),
    ("fra_Latn", "On fait un petit debrief après le standup pour valider la roadmap."),
    ("fra_Latn", "J'ai push le hotfix sur la branche main, le pipeline est enfin vert."),
    ("spa_Latn", "Acabo de subir el commit con el refactor del router y los tests pasan."),
    ("spa_Latn", "Tenemos que revisar el performance del endpoint antes del deploy."),
    ("rus_Cyrl", "Я запушил фикс в ветку, посмотри пожалуйста pull request когда будет время."),
]

# Short, high-ratio loanword / embedded-quote matrix sentences (hard T6 stress test)
SHORT_LOANWORD_HARD_SAMPLES: list[tuple[str, str]] = [
    ("eng_Latn", "tsunami warning now"),
    ("eng_Latn", "wait chotto matte"),
    ("eng_Latn", "bro said omae wa mou shindeiru"),
    ("eng_Latn", "she texted ni zai gan ma"),
    ("eng_Latn", "ramen or sushi tonight?"),
    ("eng_Latn", "major deja vu vibes"),
    ("eng_Latn", "such schadenfreude lol"),
    ("eng_Latn", "my anime karaoke list"),
    ("eng_Latn", "nice bonsai and origami"),
    ("eng_Latn", "pure zeitgeist energy"),
    ("eng_Latn", "total fiasco and coup"),
    ("eng_Latn", "spicy jalapeno tacos"),
    ("eng_Latn", "add tofu and miso"),
    ("eng_Latn", "dim sum with boba"),
    ("eng_Latn", "he spammed kusa again"),
    ("eng_Latn", "thanks habibi see ya"),
    ("eng_Latn", "sayonara old codebase"),
    ("eng_Latn", "namaste and good morning"),
    ("eng_Latn", "fiesta at my place"),
    ("eng_Latn", "faux pas at dinner"),
    ("zho_Hans", "fix 这个 bug"),
    ("zho_Hans", "去吃 sushi 吧"),
    ("zho_Hans", "太 kusa 了"),
    ("zho_Hans", "这个 PR 要 rebase"),
    ("zho_Hans", "npm install 报错了"),
    ("zho_Hans", "跑完 benchmark 了"),
    ("zho_Hans", "docker 挂了"),
    ("zho_Hans", "发个 demo 看看"),
    ("zho_Hans", "token 过期了"),
    ("zho_Hans", "缓存 cache 清一下"),
    ("zho_Hans", "看下 log 里的 error"),
    ("zho_Hans", "开个 issue 记一下"),
    ("zho_Hans", "merge 到 main 分支"),
    ("zho_Hans", "这波操作太秀 gg"),
    ("zho_Hans", "推个 hotfix 上线"),
    ("jpn_Jpan", "明日のmeeting無理"),
    ("jpn_Jpan", "このbug直して"),
    ("jpn_Jpan", "PRレビューお願い"),
    ("jpn_Jpan", "git pushできない"),
    ("jpn_Jpan", "Zoomリンク送って"),
    ("jpn_Jpan", "deploy完了したよ"),
    ("jpn_Jpan", "APIキー更新した"),
    ("jpn_Jpan", "cache消したら直った"),
    ("jpn_Jpan", "timeoutエラー出た"),
    ("jpn_Jpan", "releaseノート書いた"),
    ("kor_Hang", "이 bug 좀 봐줘"),
    ("kor_Hang", "PR merge 했어"),
    ("kor_Hang", "server log 확인해"),
    ("kor_Hang", "build 또 fail 났어"),
    ("kor_Hang", "deploy 끝났어"),
    ("deu_Latn", "Fix den Bug schnell"),
    ("deu_Latn", "PR ist ready"),
    ("deu_Latn", "Check mal die Logs"),
    ("deu_Latn", "Deploy läuft schon"),
    ("deu_Latn", "Push das auf main"),
    ("fra_Latn", "Fixe ce bug vite"),
    ("fra_Latn", "J'ai push la PR"),
    ("fra_Latn", "Le build est rouge"),
    ("fra_Latn", "Check les logs stp"),
    ("fra_Latn", "On deploy ce soir"),
    ("spa_Latn", "Arregla ese bug ya"),
    ("spa_Latn", "Haz merge del PR"),
    ("spa_Latn", "Revisa el log porfa"),
    ("spa_Latn", "El build falló otra vez"),
    ("spa_Latn", "Sube el hotfix hoy"),
]

CODE_SWITCH_SAMPLES: list[tuple[list[str], str]] = [
    (["eng_Latn", "spa_Latn"], "I was going to tell you pero se me olvidó completamente ayer."),
    (["eng_Latn", "spa_Latn"], "No te preocupes, we can finish the rest tomorrow morning."),
    (["eng_Latn", "fra_Latn"], "Honestly je ne sais pas si on aura assez de temps ce soir."),
    (["eng_Latn", "deu_Latn"], "Das macht total Sinn, let's ship this version first."),
    (["eng_Latn", "zho_Hans"], "今天太忙了，I will send you the updated document tonight."),
    (["zho_Hans", "eng_Latn"], "If the build passes tonight 我们明天早上直接发版。"),
    (["eng_Latn", "jpn_Jpan"], "Sorry for the delay, 今確認しているので少し待ってください。"),
    (["eng_Latn", "hin_Latn"], "Bro seriously kal ka match bahut crazy tha yaar."),
    (["eng_Latn", "hin_Latn"], "Meeting khatam hone ke baad let's grab some coffee outside."),
    (["eng_Latn", "kor_Hang"], "I really liked the movie 근데 결말이 조금 아쉬웠어."),
    (["fra_Latn", "ara_Latn"], "Wallah c'est trop bien, on refait ça la semaine prochaine inshallah."),
    (["eng_Latn", "tgl_Latn"], "Wait lang guys, I am still stuck in heavy traffic sa EDSA."),
    (["eng_Latn", "ind_Latn"], "Honestly aku juga bingung kenapa error ini muncul terus."),
    (["eng_Latn", "tur_Latn"], "Bence we should test the edge cases before merging anything."),
    (["eng_Latn", "rus_Cyrl"], "Wait a second, я сейчас проверю конфиг и скину тебе ссылку."),
]

# ---------------------------------------------------------------------------
# T7: Non-language noise (zxx_Zxxx) & Undetermined / Homographs (und_Zyyy)
# ---------------------------------------------------------------------------

CODE_SNIPPETS_ZXX: list[str] = [
    "def fib(n: int) -> int:\n    return n if n < 2 else fib(n - 1) + fib(n - 2)",
    "for (let i = 0; i < arr.length; i++) { sum += arr[i]; }",
    "SELECT user_id, COUNT(*) AS cnt FROM events WHERE status = 200 GROUP BY user_id;",
    "fn main() { let v: Vec<u32> = (0..10).filter(|x| x % 2 == 0).collect(); }",
    '{"model": "lect-v1", "top_k": 3, "probs": [0.912, 0.054, 0.034], "ok": true}',
    "git rebase -i HEAD~3 && cargo test --release --all-features",
    "docker compose -f compose.prod.yml up -d --build --remove-orphans",
    "const res = await fetch('/api/v2/items?limit=50', { headers: { Authorization: tok } });",
    "int* ptr = static_cast<int*>(malloc(sizeof(int) * 64)); if (!ptr) return -1;",
    "kubectl get pods -n prod -o jsonpath='{.items[*].metadata.name}'",
    "^[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\\.[a-zA-Z]{2,}$",
    "2026-12-11T18:20:04.192Z INFO http_server req_id=9f8a12 status=200 latency_ms=4.3",
    "Traceback (most recent call last):\n  File \"main.py\", line 42, in <module>\nKeyError: 'id'",
    "import numpy as np; x = np.linalg.svd(a, full_matrices=False)",
    "CREATE INDEX idx_orders_created_at ON orders (created_at DESC);",
    "<div class=\"flex items-center gap-2\"><span data-id=\"42\">#FF5733</span></div>",
    "export PATH=\"$HOME/.cargo/bin:$PATH\" && uv sync --frozen",
    "padding: 12px 16px; border-radius: 8px; background-color: rgba(15, 23, 42, 0.92);",
    "struct Vec3 { float x, y, z; };",
    "0 4 * * 1-5 /usr/local/bin/backup.sh --incremental >> /var/log/backup.log 2>&1",
    "pip install --no-cache-dir -r requirements.txt",
    "curl -sS -X POST https://api.example.com/v1/ping -H 'Content-Type: application/json'",
    "return std::clamp(val, 0.0f, 1.0f);",
    "match result { Ok(v) => v, Err(e) => panic!(\"{:?}\", e) }",
    "awk -F'\\t' '$3 > 0.95 { print $1, $2 }' scores.tsv | sort -k2 -nr",
    # Non-English comments/identifiers inside code/logs (still zxx_Zxxx code noise)
    "SELECT id, name FROM users WHERE status = '正常' LIMIT 20;",
    "const cfg = { timeout: 3000, msg: '接続エラー', retry: true };",
    "2026-12-11 19:02:11 ERROR [worker-3] 连接超时 retry=3/5 host=10.0.0.8",
    "# 计算梯度并更新权重\nloss.backward(); optimizer.step(); optimizer.zero_grad()",
    "curl -H 'Accept-Language: ja-JP' https://api.example.jp/v1/items?id=901",
    '{"err_code": 502, "path": "/api/v1/pay", "trace_id": "a1b2c3d4"}',
    "chmod +x ./scripts/run_eval.sh && ./scripts/run_eval.sh --split=full",
    "from pathlib import Path; files = sorted(Path('data').glob('*.parquet'))",
    "docker logs --tail 200 -f nginx-proxy | grep -E '50[0-4]'",
    "Exception in thread \"main\" java.lang.NullPointerException at App.java:108",
    "CFLAGS=-O3 -march=native -Wall -Wextra make -j$(nproc)",
    "rgb(37, 99, 235) -> #2563eb / hsl(221, 83%, 53%)",
    "rsync -avz --progress ./dist/ root@192.168.1.231:/srv/app/",
    "pytest -k 'test_decontam and not slow' --tb=short -q",
    "tar -I 'zstd -19' -cf backup_20261211.tar.zst ./models",
]

STRUCTURED_NOISE_ZXX: list[str] = [
    "https://github.com/LiJiaHua1024/lect/blob/main/pyproject.toml",
    "https://api.example.org/v3/search?q=foo%20bar&page=2#results",
    "C:\\Users\\admin\\AppData\\Local\\Temp\\build_20261211.log",
    "/var/lib/postgresql/16/main/pg_wal/000000010000000000000004",
    "alice.smith+dev@sub.company-domain.co.uk",
    "550e8400-e29b-41d4-a716-446655440000",
    "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855",
    "192.168.1.231:8080",
    "2001:0db8:85a3:0000:0000:8a2e:0370:7334",
    "+86-138-0013-8000",
    "2026-12-11 18:15:30+08:00",
    "v2.14.3-rc.1+build.4092",
    "12, 45.67, -0.0031, 98123.4, 0.0, 1.25e-06",
    "E = mc^2; f(x) = 3x^2 + 2x - 7 = 0",
    "SKU-99482-XL / LOT#2026Q4-0881",
    "0xDEADBEEF 0x00FF1A2B 0x7FFFFFFF",
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36",
    "sha256:9f86d081884c7d659a2feaa0c55ad015a3bf4f1b2b0b822cd15d6c15b0f00a08",
    "ISBN 978-0-13-468599-1",
    "39.9042° N, 116.4074° E",
    "1024x768 @ 144Hz RGB888",
    "RTX 4070 SUPER / R5 5600X / 32GB DDR4-3200",
    "GET /healthz HTTP/1.1 200 18B",
    "BTC/USDT 98420.50 (+2.14%)",
    "A1:F42 =SUM(B2:B41)/COUNTA(B2:B41)",
]

SYMBOLS_GIBBERISH_ZXX: list[str] = [
    "1234567890",
    "00000000",
    "3.141592653589793",
    "!!!???...",
    "--------========",
    "😂😂😂🔥🔥👍",
    "🎉🚀✨💯🙌",
    "(╯°□°）╯︵ ┻━┻",
    "¯\\_(ツ)_/¯",
    "(づ｡◕‿‿◕｡)づ",
    "asdfghjkl",
    "qwertyuiop",
    "zxcvbnm",
    "qazwsxedcrfvtgb",
    "jjjjjjjjjjjj",
    "aaaaaaaaaaaa",
    "xkcdqzvjwpml",
    "hjsdfkjhdsfkjh",
    "lkjhgfdsapoiuy",
    "1111 2222 3333 4444",
    "*** ### @@@ $$$",
    "[]{}()<>",
    "...",
    "???",
    "^_^ :D >_< o_O",
]

AMBIGUOUS_UND_SAMPLES: list[tuple[str, list[str]]] = [
    ("ok", ["eng_Latn", "und_Zyyy"]),
    ("gg", ["und_Zyyy"]),
    ("ez", ["und_Zyyy"]),
    ("afk", ["und_Zyyy"]),
    ("brb", ["und_Zyyy"]),
    ("lol", ["und_Zyyy"]),
    ("wtf", ["und_Zyyy"]),
    ("no", ["eng_Latn", "spa_Latn", "ita_Latn", "jpn_Latn"]),
    ("die", ["eng_Latn", "deu_Latn", "zho_Latn"]),
    ("come", ["eng_Latn", "ita_Latn"]),
    ("pain", ["eng_Latn", "fra_Latn"]),
    ("son", ["eng_Latn", "fra_Latn", "spa_Latn", "tur_Latn"]),
    ("man", ["eng_Latn", "deu_Latn", "swe_Latn", "zho_Latn"]),
    ("in", ["eng_Latn", "deu_Latn", "ita_Latn", "nld_Latn"]),
    ("a", ["eng_Latn", "spa_Latn", "fra_Latn", "ita_Latn", "por_Latn"]),
    ("hi", ["eng_Latn", "jpn_Latn"]),
    ("yo", ["spa_Latn", "eng_Latn", "jpn_Latn"]),
    ("si", ["spa_Latn", "ita_Latn", "fra_Latn", "zho_Latn"]),
    ("da", ["deu_Latn", "rus_Latn", "ron_Latn", "zho_Latn", "jpn_Latn"]),
    ("ja", ["deu_Latn", "nld_Latn", "swe_Latn", "pol_Latn"]),
    ("he", ["eng_Latn", "zho_Latn", "spa_Latn"]),
    ("me", ["eng_Latn", "spa_Latn", "fra_Latn", "zho_Latn"]),
    ("to", ["eng_Latn", "jpn_Latn", "pol_Latn", "ces_Latn"]),
    ("so", ["eng_Latn", "deu_Latn", "jpn_Latn"]),
    ("pan", ["eng_Latn", "spa_Latn", "pol_Latn", "jpn_Latn", "zho_Latn"]),
    ("chat", ["eng_Latn", "fra_Latn"]),
    ("hotel", ["eng_Latn", "fra_Latn", "deu_Latn", "spa_Latn", "nld_Latn"]),
    ("taxi", ["eng_Latn", "fra_Latn", "deu_Latn", "spa_Latn", "ita_Latn"]),
    ("radio", ["eng_Latn", "fra_Latn", "deu_Latn", "spa_Latn", "ita_Latn"]),
    ("menu", ["eng_Latn", "fra_Latn", "por_Latn", "ces_Latn"]),
]

# ---------------------------------------------------------------------------
# T8: Caller Prior / Candidate-Subset Disambiguation
# ---------------------------------------------------------------------------

PRIOR_CASES: list[tuple[str, str, list[str]]] = [
    # Homographs resolved by disjoint candidate sets
    ("die", "deu_Latn", ["deu_Latn", "fra_Latn", "spa_Latn"]),
    ("die", "eng_Latn", ["eng_Latn", "fra_Latn", "spa_Latn"]),
    ("pain", "fra_Latn", ["fra_Latn", "deu_Latn", "ita_Latn"]),
    ("pain", "eng_Latn", ["eng_Latn", "deu_Latn", "ita_Latn"]),
    ("come", "ita_Latn", ["ita_Latn", "deu_Latn", "fra_Latn"]),
    ("come", "eng_Latn", ["eng_Latn", "deu_Latn", "fra_Latn"]),
    ("chat", "fra_Latn", ["fra_Latn", "deu_Latn", "spa_Latn"]),
    ("chat", "eng_Latn", ["eng_Latn", "deu_Latn", "spa_Latn"]),
    ("gift", "deu_Latn", ["deu_Latn", "fra_Latn", "ita_Latn"]),
    ("gift", "eng_Latn", ["eng_Latn", "fra_Latn", "ita_Latn"]),
    ("fast", "deu_Latn", ["deu_Latn", "fra_Latn", "spa_Latn"]),
    ("fast", "eng_Latn", ["eng_Latn", "fra_Latn", "spa_Latn"]),
    ("bald", "deu_Latn", ["deu_Latn", "fra_Latn", "ita_Latn"]),
    ("bald", "eng_Latn", ["eng_Latn", "fra_Latn", "ita_Latn"]),
    ("kind", "deu_Latn", ["deu_Latn", "fra_Latn", "spa_Latn"]),
    ("kind", "eng_Latn", ["eng_Latn", "fra_Latn", "spa_Latn"]),
    ("son", "spa_Latn", ["spa_Latn", "deu_Latn", "ita_Latn"]),
    ("son", "tur_Latn", ["tur_Latn", "deu_Latn", "ita_Latn"]),
    ("pan", "spa_Latn", ["spa_Latn", "deu_Latn", "fra_Latn"]),
    ("pan", "pol_Latn", ["pol_Latn", "deu_Latn", "fra_Latn"]),
    ("no", "jpn_Latn", ["jpn_Latn", "zho_Latn", "kor_Latn"]),
    ("ni", "zho_Latn", ["zho_Latn", "eng_Latn", "fra_Latn"]),
    ("da", "rus_Latn", ["rus_Latn", "eng_Latn", "fra_Latn"]),
    ("si", "spa_Latn", ["spa_Latn", "eng_Latn", "deu_Latn"]),
    ("ja", "deu_Latn", ["deu_Latn", "eng_Latn", "fra_Latn"]),
    # Short informal chats that suffer from rare-language stealing in unconstrained mode
    ("hold on pls", "eng_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("dont rush", "eng_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("wait a sec", "eng_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("c'est bon", "fra_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("ca va bien", "fra_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("alles klar", "deu_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("kein problem", "deu_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("muy bien", "spa_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("todo listo", "spa_Latn", ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn"]),
    ("va bene", "ita_Latn", ["eng_Latn", "ita_Latn", "fra_Latn", "deu_Latn"]),
    ("tudo bem", "por_Latn", ["eng_Latn", "por_Latn", "spa_Latn", "fra_Latn"]),
    ("goed gedaan", "nld_Latn", ["eng_Latn", "nld_Latn", "deu_Latn", "fra_Latn"]),
    ("tack sa mycket", "swe_Latn", ["eng_Latn", "swe_Latn", "deu_Latn", "fra_Latn"]),
    ("ni hao ma", "zho_Latn", ["eng_Latn", "zho_Latn", "jpn_Latn", "kor_Latn"]),
    ("hao de", "zho_Latn", ["eng_Latn", "zho_Latn", "jpn_Latn", "kor_Latn"]),
    ("zen me le", "zho_Latn", ["eng_Latn", "zho_Latn", "jpn_Latn", "kor_Latn"]),
    ("arigato ne", "jpn_Latn", ["eng_Latn", "zho_Latn", "jpn_Latn", "kor_Latn"]),
    ("maji de", "jpn_Latn", ["eng_Latn", "zho_Latn", "jpn_Latn", "kor_Latn"]),
    ("gwaenchana", "kor_Latn", ["eng_Latn", "zho_Latn", "jpn_Latn", "kor_Latn"]),
    ("mianhae", "kor_Latn", ["eng_Latn", "zho_Latn", "jpn_Latn", "kor_Latn"]),
    ("privet drug", "rus_Latn", ["eng_Latn", "rus_Latn", "deu_Latn", "fra_Latn"]),
    ("yalla habibi", "ara_Latn", ["eng_Latn", "ara_Latn", "fra_Latn", "tur_Latn"]),
    ("shukran", "ara_Latn", ["eng_Latn", "ara_Latn", "fra_Latn", "tur_Latn"]),
    ("kya hua", "hin_Latn", ["eng_Latn", "hin_Latn", "ara_Latn", "zho_Latn"]),
    ("cam on nha", "vie_Latn", ["eng_Latn", "vie_Latn", "zho_Latn", "jpn_Latn"]),
]


def build_curated_samples() -> list[Sample]:
    samples: list[Sample] = []

    def add_batch(
        items: list[str],
        *,
        label: str,
        track: str,
        subtrack: str,
        prefix: str,
        is_synthetic: bool = False,
        meta: dict[str, Any] | None = None,
    ) -> None:
        for i, text in enumerate(items):
            samples.append(
                Sample(
                    id=f"curated:{prefix}:{i:04d}",
                    text=text,
                    label=label,
                    track=track,
                    subtrack=subtrack,
                    source="lectbench_curated",
                    is_synthetic=is_synthetic,
                    meta=dict(meta) if meta else {},
                )
            )

    # T4: Informal keyboard romanizations
    add_batch(ZHO_LATN_STANDARD, label="zho_Latn", track="T4_romanized", subtrack="curated_pinyin_spaced", prefix="zh_latn_sp")
    add_batch(ZHO_LATN_COMPACT_AND_V, label="zho_Latn", track="T4_romanized", subtrack="curated_pinyin_compact_v", prefix="zh_latn_cv")
    add_batch(JPN_LATN_SAMPLES, label="jpn_Latn", track="T4_romanized", subtrack="curated_romaji", prefix="ja_latn")
    add_batch(KOR_LATN_SAMPLES, label="kor_Latn", track="T4_romanized", subtrack="curated_kor_latn", prefix="ko_latn")
    add_batch(RUS_LATN_SAMPLES, label="rus_Latn", track="T4_romanized", subtrack="curated_rus_latn", prefix="ru_latn")
    add_batch(ARA_LATN_SAMPLES, label="ara_Latn", track="T4_romanized", subtrack="curated_arabizi", prefix="ar_latn")
    add_batch(HIN_LATN_SAMPLES, label="hin_Latn", track="T4_romanized", subtrack="curated_hinglish", prefix="hi_latn")
    add_batch(ELL_LATN_SAMPLES, label="ell_Latn", track="T4_romanized", subtrack="curated_greeklish", prefix="el_latn")
    add_batch(FAS_LATN_SAMPLES, label="fas_Latn", track="T4_romanized", subtrack="curated_finglish", prefix="fa_latn")
    add_batch(THA_LATN_SAMPLES, label="tha_Latn", track="T4_romanized", subtrack="curated_tha_latn", prefix="th_latn")
    add_batch(UKR_LATN_SAMPLES, label="ukr_Latn", track="T4_romanized", subtrack="curated_ukr_latn", prefix="uk_latn")

    # T5 supplement: Asian close varieties & diacritic stripping
    add_batch(VIE_NODIAC_SAMPLES, label="vie_Latn", track="T5_orthography", subtrack="curated_vie_no_diacritics", prefix="vi_nodiac")
    add_batch(ZHO_HANS_CLOSE, label="zho_Hans", track="T5_orthography", subtrack="curated_cjk_variants", prefix="zh_hans")
    add_batch(ZHO_HANT_CLOSE, label="zho_Hant", track="T5_orthography", subtrack="curated_cjk_variants", prefix="zh_hant")
    add_batch(YUE_HANT_CLOSE, label="yue_Hant", track="T5_orthography", subtrack="curated_cjk_variants", prefix="yue_hant")
    for i, (lbl, text) in enumerate(IND_VS_ZSM):
        samples.append(
            Sample(
                id=f"curated:id_ms:{i:04d}",
                text=text,
                label=lbl,
                track="T5_orthography",
                subtrack="curated_ind_zsm",
                source="lectbench_curated",
            )
        )
    for i, (lbl, text) in enumerate(EUROPEAN_WITH_DIACRITICS):
        stripped = _strip_diacritics(text)
        samples.append(
            Sample(
                id=f"curated:eu_nodiac:{i:04d}",
                text=stripped,
                label=lbl,
                track="T5_orthography",
                subtrack="curated_eu_no_diacritics",
                source="lectbench_curated",
                is_synthetic=True,
                meta={"transform": "strip_diacritics"},
            )
        )

    # T6: Loanwords / quotes (single matrix language) & code-switching
    for i, (lbl, text) in enumerate(LOANWORD_MATRIX_SAMPLES):
        samples.append(
            Sample(
                id=f"curated:loanword:{i:04d}",
                text=text,
                label=lbl,
                track="T6_mixed",
                subtrack="curated_loanword_matrix",
                source="lectbench_curated",
            )
        )
    for i, (lbl, text) in enumerate(SHORT_LOANWORD_HARD_SAMPLES):
        samples.append(
            Sample(
                id=f"curated:shortloan:{i:04d}",
                text=text,
                label=lbl,
                track="T6_mixed",
                subtrack="curated_short_loanword_hard",
                source="lectbench_curated",
            )
        )
    for i, (lbls, text) in enumerate(CODE_SWITCH_SAMPLES):
        samples.append(
            Sample(
                id=f"curated:cs:{i:04d}",
                text=text,
                label=lbls[0],
                accepted_labels=list(lbls),
                track="T6_mixed",
                subtrack="curated_code_switch",
                source="lectbench_curated",
                meta={"languages": lbls},
            )
        )

    # T7: Non-language noise & undetermined homographs
    add_batch(CODE_SNIPPETS_ZXX, label="zxx_Zxxx", track="T7_noise", subtrack="curated_code_snippet", prefix="code")
    add_batch(STRUCTURED_NOISE_ZXX, label="zxx_Zxxx", track="T7_noise", subtrack="curated_structured_noise", prefix="struct")
    add_batch(SYMBOLS_GIBBERISH_ZXX, label="zxx_Zxxx", track="T7_noise", subtrack="curated_symbols_gibberish", prefix="gibber")
    for i, (text, cands) in enumerate(AMBIGUOUS_UND_SAMPLES):
        samples.append(
            Sample(
                id=f"curated:ambig:{i:04d}",
                text=text,
                label="und_Zyyy",
                accepted_labels=["und_Zyyy", "zxx_Zxxx"],
                track="T7_noise",
                subtrack="curated_ambiguous_short",
                source="lectbench_curated",
                meta={"plausible_languages": cands},
            )
        )

    # T8: Caller prior / candidate-subset disambiguation
    for i, (text, lbl, cands) in enumerate(PRIOR_CASES):
        samples.append(
            Sample(
                id=f"curated:prior:{i:04d}",
                text=text,
                label=lbl,
                track="T8_prior",
                subtrack="curated_prior_disambig",
                source="lectbench_curated",
                prior_candidates=list(cands),
            )
        )

    return samples


def export_curated_bundle(out_dir: Path) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    samples = build_curated_samples()
    archive_path = out_dir / "lectbench_curated.jsonl.zst"
    info = write_jsonl_zst(archive_path, samples)
    (out_dir / "CANARY.txt").write_text(CANARY_STRING + "\n", encoding="utf-8")

    by_track: dict[str, int] = {}
    by_subtrack: dict[str, int] = {}
    for s in samples:
        by_track[s.track] = by_track.get(s.track, 0) + 1
        by_subtrack[s.subtrack] = by_subtrack.get(s.subtrack, 0) + 1

    meta = {
        "canary": CANARY_STRING,
        "license": "CC0-1.0",
        "total": len(samples),
        "by_track": by_track,
        "by_subtrack": by_subtrack,
        "archive": {
            "filename": archive_path.name,
            "file_bytes": info["file_bytes"],
            "file_sha256": info["file_sha256"],
            "content_sha256": info["content_sha256"],
        },
    }
    (out_dir / "metadata.json").write_text(
        json.dumps(meta, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return meta


if __name__ == "__main__":
    summary = export_curated_bundle(Path(__file__).resolve().parent / "curated")
    print(json.dumps(summary, indent=2, ensure_ascii=False))

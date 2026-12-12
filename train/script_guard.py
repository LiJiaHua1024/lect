"""Unicode script purity guards and 50-dim dense structural/script feature extractor.

Shared between data cleaning (filtering mislabeled web crawl lines) and model
inference (fast O(N) script & structural feature branch) so train and inference
features stay strictly identical.
"""

from __future__ import annotations

import math
from collections import Counter

import numpy as np

from bench.taxonomy import V1_CORE_LABELS

V1_LABELS_ORDERED: tuple[str, ...] = tuple(sorted(V1_CORE_LABELS))
LABEL_TO_ID: dict[str, int] = {lbl: idx for idx, lbl in enumerate(V1_LABELS_ORDERED)}
NUM_CLASSES: int = len(V1_LABELS_ORDERED)

# 27 Unicode script channels + 13 structural / noise channels = 40 dense features
SCRIPT_NAMES: tuple[str, ...] = (
    "Latn_ascii",  # 0
    "Latn_ext",    # 1
    "Han",         # 2
    "Hira",        # 3
    "Kata",        # 4
    "Hang",        # 5
    "Cyrl",        # 6
    "Arab",        # 7
    "Deva",        # 8
    "Beng",        # 9
    "Taml",        # 10
    "Telu",        # 11
    "Thai",        # 12
    "Grek",        # 13
    "Hebr",        # 14
    "Armn",        # 15
    "Geor",        # 16
    "Ethi",        # 17
    "Khmr",        # 18
    "Laoo",        # 19
    "Mymr",        # 20
    "Sinh",        # 21
    "Gujr",        # 22
    "Guru",        # 23
    "Knda",        # 24
    "Mlym",        # 25
    "Orya",        # 26
)
NUM_SCRIPTS: int = len(SCRIPT_NAMES)
D_STRUCT: int = NUM_SCRIPTS + 23  # 50 dense features (27 scripts + 23 structural/noise cues)

SCRIPT_TAG_TO_IDX: dict[str, int] = {
    "Cyrl": 6,
    "Arab": 7,
    "Deva": 8,
    "Beng": 9,
    "Taml": 10,
    "Telu": 11,
    "Thai": 12,
    "Grek": 13,
    "Hebr": 14,
    "Armn": 15,
    "Geor": 16,
    "Ethi": 17,
    "Khmr": 18,
    "Laoo": 19,
    "Mymr": 20,
    "Sinh": 21,
    "Gujr": 22,
    "Guru": 23,
    "Knda": 24,
    "Mlym": 25,
    "Orya": 26,
    "Hang": 5,
}

_CODE_PUNCT = frozenset("{}[]()<>;=/*&|^~@#\\$`_+%|")
_PROSE_PUNCT = frozenset(",.!?:;\"'-—–…·，。！？、；：“”‘’（）《》「」『』【】¡¿«»")

# High-frequency strictly-Simplified vs strictly-Traditional CJK characters (data quality guard only)
_SIMP_ONLY = frozenset(
    "这为发国学时会来对动说关经过现开实业无长样应问题种听体给从边记让见车书话问点气头马鱼鸟"
    "东两严丽举义乐习乡买乱争亲亿仅仆仑仓仪们价众优伙会伟传伤伦伪伫伯伴伸似但位低住佑体何余"
    "作你佣佩佳使侄例供依侠侣侦侧侨侪侬侯侵便促俄俊俏俐俑俗俘俚保俞信俩俭修俯俱俸俺俾仓个倍"
    "们倒倔候借倦伦值假伟偏做停健侧偶偷偿傀傅傍储催傲傻像僚僧僵僻儒尽层岁岛岭岳峡峰崇川州巡"
    "帅师帐帜带帧席帮常币干广庄庆庇床应庙庞废度座库庭康庸廉廊廓广开异弃张弥弦弯弹强归当录彦"
    "彻径从御复微德忆忧怀态怂怜思急总恋恳恶恼悬悯惊惠惧惨惩惫惭惯愤愿慑战戏户扎扑打执扩扫扬"
    "扰扶批找承技抄把抑抓投抗折抚抛抠抡抢护报抬抱抵抹抽担拆拉拌拍拐拒拓拔拖拘拙招拜拟拥拦拧"
    "拨择括拭拯拱拳拷拼拾拿持挂指按挎挑挖挚挛挤挥挪振挺挽挟捆捉捕损捡换捣捧据捶捷捻掀扫授掉"
    "掌掏排掖掘掠探接控推掩措掷掸揉描提插揖扬换握揣揩揪揭援搀搁搂搅搏搓搜搞搬搭携摄摆摇摊摔"
    "摘摧摩摸撑撒撕撞撤撩撬播撮撰扑撵撼擂擅操擎擒据挤擦攀攒攘摄攒摊"
    "爱罢办帮宝报备笔毕边变标表别宾补布才参惨产长尝场厂车彻尘陈称撑迟齿冲虫宠抽筹丑厨础处触"
    "辞聪从丛错达带单担胆导岛灯邓敌涤递点电垫淀调叠钉顶东动冻栋斗独读赌镀锻断队对吨顿夺鹅额"
    "恶儿尔发罚阀法繁饭范飞费纷坟奋粪丰风凤肤妇复盖干赶感刚钢纲岗港个给根跟更工贡沟构购够谷"
    "顾刮关观馆惯广归龟规轨贵国过骇韩汉号合贺黑恒轰红鸿后护华划画话怀坏欢还环换唤黄谎挥辉毁"
    "汇会绘荤浑魂活火获击机鸡积极级挤几剂济继纪际家价驾架坚间艰监兼减检简见件建剑舰姜将奖讲"
    "酱降胶浇骄娇搅缴轿较阶节杰洁结诫届进尽紧仅锦谨进劲晋浸经惊竞净静镜纠旧救举剧据距惧卷决"
    "绝军钧骏开凯刊壳课垦恳坑空孔控库裤夸块快宽矿旷况亏窥馈扩阔腊蜡来赖兰拦栏蓝览烂劳涝乐雷"
    "类泪离礼丽励历厉立连帘怜联廉脸练炼粮凉两谅辆疗辽了猎临邻龄领岭刘留流龙楼漏卢芦炉鲁陆录"
    "鹿禄路驴旅铝律虑绿乱略伦论轮罗逻萝锣骆妈玛码马吗买迈卖麦满漫猫毛么没梅媒每美门们闷锰梦"
    "弥迷谜米觅绵缅面庙灭蔑民敏鸣铭谬谋亩木幕拿哪纳钠难挠脑闹内嫩能拟腻酿鸟尿宁凝牛钮纽农浓"
    "弄奴努怒女暖挪诺哦欧殴偶爬怕拍排牌盘判叛庞旁胖抛跑泡赔陪配佩喷盆鹏膨捧碰批披劈皮疲脾匹"
    "偏篇片骗飘票拼贫频品聘平评凭苹果泼颇婆迫破剖扑铺朴葡蒲谱七妻栖戚期欺漆齐其奇歧祈棋旗企"
    "启起气弃汽泣契器恰洽牵铅迁签谦钱钳前潜浅遣欠枪腔强墙抢悄敲乔桥瞧巧壳切茄且怯窃亲侵钦琴"
    "禽勤青轻倾清情晴庆穷丘秋求球区曲驱屈躯趋取娶去趣圈权全泉拳犬劝券缺却确鹊裙群然燃染让饶"
    "扰绕惹热人仁忍认任扔仍日荣绒容融熔柔揉肉如儒乳辱入软锐瑞润若弱撒洒萨塞赛三伞散桑丧扫嫂"
    "色森僧杀沙纱傻啥筛晒山删杉衫闪陕扇善伤商赏上尚烧稍勺少哨奢蛇舍设社射涉摄申伸身深神审婶"
    "肾慎渗声生牲胜绳省圣盛剩尸失师诗施狮湿十什石时识实拾蚀食史使始驶士氏世市示式事侍势视试"
    "饰室是适逝释收手守首寿受兽售授瘦书殊梳舒疏输叔淑熟暑署属鼠术述树竖数刷耍衰摔甩帅栓双霜"
    "爽谁水税睡顺说硕丝司私思斯撕死四寺似饲肆松耸宋诵送颂搜艘苏俗素速宿塑酸蒜算虽随岁碎穗孙"
    "损笋缩所索锁他它她塌塔踏台抬太态泰贪摊滩坛谈痰潭坦毯叹炭探汤唐堂塘糖躺趟涛掏逃桃陶淘讨"
    "套特疼腾誊梯踢提题蹄体替天添田甜填挑条跳贴铁厅听烃廷亭庭停挺通同铜童统桶筒痛偷头投透突"
    "图徒涂途屠土吐兔团推腿退吞屯拖托脱驼妥椭拓挖哇蛙娃瓦袜歪外弯湾丸完玩顽挽晚碗万汪亡王网"
    "往忘旺望危威微为围违唯维伟伪尾纬委萎卫未位味畏胃喂魏温文纹闻稳问翁窝我沃卧握乌污屋无吴"
    "吾梧五午伍武侮舞务物误悟雾西吸希昔析息悉惜稀溪锡膝习席袭媳洗喜戏系细隙虾瞎峡狭霞下吓夏"
    "仙先纤掀鲜闲弦贤咸衔嫌显险县现线限宪陷馅羡献乡相香箱详祥翔享响想向巷项象像橡削消宵萧销"
    "小晓孝效校笑啸些歇协邪胁斜谐携鞋写泄泻卸屑械谢心辛欣新薪信兴星腥刑行形型醒姓幸性凶兄匈"
    "胸雄熊休修羞朽秀绣袖锈须虚需徐许叙序畜绪续絮婿宣悬旋选癣炫学穴雪血勋熏寻巡旬询循训讯迅"
    "压呀鸦鸭牙芽崖哑雅亚咽烟淹延严言岩沿炎研盐颜掩眼演厌宴艳验焰雁燕央扬羊阳杨洋仰养氧样邀"
    "腰摇遥窑谣咬药要耀爷也冶野业叶页夜液一伊衣医依仪夷宜姨移遗疑乙已以蚁倚椅义亿忆艺议亦异"
    "役译易疫益谊意溢毅翼因阴音姻银引饮隐印英樱鹰迎盈营蝇赢影映硬佣拥庸永咏泳勇涌用优忧幽悠"
    "尤由邮犹油游友有又右幼佑诱于予余鱼娱渔愉愚与宇羽雨语玉育郁狱浴预域欲喻寓御裕遇愈誉冤元"
    "园员圆原援源缘远院愿约月岳悦阅跃越云匀允陨运晕韵孕杂砸灾栽宰载再在咱暂赞脏葬遭糟早枣澡"
    "藻灶皂造噪燥躁则择泽责贼怎增赠扎渣札轧闸眨榨乍炸诈摘宅窄债寨沾粘瞻斩展盏崭占战站栈绽章"
    "张彰樟涨掌丈仗帐杖账胀障招昭找沼召兆赵照罩遮折哲者锗这浙针侦珍真诊枕阵振镇震争征挣睁蒸"
    "整正证郑政症之支汁芝枝知织肢脂蜘执直值职植殖止只旨址纸指趾至志制治质致智置中忠终钟肿种"
    "仲众重州舟周洲粥轴肘帚昼皱骤朱株珠诸猪竹烛逐主煮嘱瞩住助注贮驻柱祝著铸筑抓爪专砖转赚庄"
    "装妆壮状撞追准捉桌拙卓酌着啄琢资姿滋紫子籽字自宗综棕踪总纵走奏租足族阻组祖钻嘴最罪醉尊"
    "遵昨左作坐座做"
)
_TRAD_ONLY = frozenset(
    "這為發國學時會來對動說關經過現開實業無長樣應問題種聽體給從邊記讓見車書話問點氣頭馬魚鳥"
    "東兩嚴麗舉義樂習鄉買亂爭親億僅僕侖倉儀們價眾優夥會偉傳傷倫偽佇伯伴伸似但位低住佑體何餘"
    "作你傭佩佳使侄例供依俠侶偵側僑儕儂侯侵便促俄俊俏俐俑俗俘俚保俞信倆儉修俯俱俸俺俾倉個倍"
    "們倒倔候借倦倫值假偉偏做停健側偶偷償傀傅傍儲催傲傻像僚僧僵僻儒盡層歲島嶺岳峽峰崇川州巡"
    "帥師帳幟帶幀席幫常幣幹廣莊慶庇床應廟龐廢度座庫庭康庸廉廊廓廣開異棄張彌弦彎彈強歸當錄彥"
    "徹徑從御復微德憶憂懷態慫憐思急總戀懇惡惱懸憫驚惠懼慘懲憊慚慣憤願懾戰戲戶扎撲打執擴掃揚"
    "擾扶批找承技抄把抑抓投抗折撫拋摳掄搶護報抬抱抵抹抽擔拆拉拌拍拐拒拓拔拖拘拙招拜擬擁攔擰"
    "撥擇括拭拯拱拳拷拼拾拿持掛指按挎挑挖摯攣擠揮挪振挺挽挾捆捉捕損撿換搗捧據捶捷捻掀掃授掉"
    "掌掏排掖掘掠探接控推掩措擲撣揉描提插揖揚換握揣揩揪揭援攙擱摟攪搏搓搜搞搬搭攜攝擺搖攤摔"
    "摘摧摩摸撐撒撕撞撤撩撬播撮撰撲攆撼擂擅操擎擒據擠擦攀攢攘攝攢攤"
    "愛罷辦幫寶報備筆畢邊變標表別賓補布才參慘產長嘗場廠車徹塵陳稱撐遲齒沖蟲寵抽籌醜廚礎處觸"
    "辭聰從叢錯達帶單擔膽導島燈鄧敵滌遞點電墊澱調疊釘頂東動凍棟鬥獨讀賭鍍鍛斷隊對噸頓奪鵝額"
    "惡兒爾發罰閥法繁飯範飛費紛墳奮糞豐風鳳膚婦復蓋幹趕感剛鋼綱崗港個給根跟更工貢溝構購夠穀"
    "顧刮關觀館慣廣歸龜規軌貴國過駭韓漢號合賀黑恆轟紅鴻後護華劃畫話懷壞歡還環換喚黃謊揮輝毀"
    "匯會繪葷渾魂活火獲擊機雞積極級擠幾劑濟繼紀際家價駕架堅間艱監兼減檢簡見件建劍艦薑將獎講"
    "醬降膠澆驕嬌攪繳轎較階節傑潔結誡屆進盡緊僅錦謹進勁晉浸經驚競淨靜鏡糾舊救舉劇據距懼卷決"
    "絕軍鈞駿開凱刊殼課墾懇坑空孔控庫褲誇塊快寬礦曠況虧窺饋擴闊臘蠟來賴蘭攔欄藍覽爛勞澇樂雷"
    "類淚離禮麗勵歷厲立連簾憐聯廉臉練煉糧涼兩諒輛療遼了獵臨鄰齡領嶺劉留流龍樓漏盧蘆爐魯陸錄"
    "鹿祿路驢旅鋁律慮綠亂略倫論輪羅邏蘿鑼駱媽瑪碼馬嗎買邁賣麥滿漫貓毛麼沒梅媒每美門們悶錳夢"
    "彌迷謎米覓綿緬面廟滅蔑民敏鳴銘謬謀畝木幕拿哪納鈉難撓腦鬧內嫩能擬膩釀鳥尿寧凝牛鈕紐農濃"
    "弄奴努怒女暖挪諾哦歐毆偶爬怕拍排牌盤判叛龐旁胖拋跑泡賠陪配佩噴盆鵬膨捧碰批披劈皮疲脾匹"
    "偏篇片騙飄票拼貧頻品聘平評憑蘋果潑頗婆迫破剖撲鋪樸葡蒲譜七妻棲戚期欺漆齊其奇歧祈棋旗企"
    "啟起氣棄汽泣契器恰洽牽鉛遷簽謙錢鉗前潛淺遣欠槍腔強牆搶悄敲喬橋瞧巧殼切茄且怯竊親侵欽琴"
    "禽勤青輕傾清情晴慶窮丘秋求球區曲驅屈軀趨取娶去趣圈權全泉拳犬勸券缺卻確鵲裙群然燃染讓饒"
    "擾繞惹熱人仁忍認任扔仍日榮絨容融熔柔揉肉如儒乳辱入軟銳瑞潤若弱撒灑薩塞賽三傘散桑喪掃嫂"
    "色森僧殺沙紗傻啥篩曬山刪杉衫閃陝扇善傷商賞上尚燒稍勺少哨奢蛇舍設社射涉攝申伸身深神審嬸"
    "腎慎滲聲生牲勝繩省聖盛剩屍失師詩施獅濕十什石時識實拾蝕食史使始駛士氏世市示式事侍勢視試"
    "飾室是適逝釋收手守首壽受獸售授瘦書殊梳舒疏輸叔淑熟暑署屬鼠術述樹豎數刷耍衰摔甩帥栓雙霜"
    "爽誰水稅睡順說碩絲司私思斯撕死四寺似飼肆松聳宋誦送頌搜艘蘇俗素速宿塑酸蒜算雖隨歲碎穗孫"
    "損筍縮所索鎖他它她塌塔踏台抬太態泰貪攤灘壇談痰潭坦毯嘆炭探湯唐堂塘糖躺趟濤掏逃桃陶淘討"
    "套特疼騰謄梯踢提題蹄體替天添田甜填挑條跳貼鐵廳聽烴廷亭庭停挺通同銅童統桶筒痛偷頭投透突"
    "圖徒塗途屠土吐兔團推腿退吞屯拖托脫駝妥橢拓挖哇蛙娃瓦襪歪外彎灣丸完玩頑挽晚碗萬汪亡王網"
    "往忘旺望危威微為圍違唯維偉偽尾緯委萎衛未位味畏胃喂魏溫文紋聞穩問翁窩我沃臥握烏污屋無吳"
    "吾梧五午伍武侮舞務物誤悟霧西吸希昔析息悉惜稀溪錫膝習席襲媳洗喜戲系細隙蝦瞎峽狹霞下嚇夏"
    "仙先纖掀鮮閒弦賢咸銜嫌顯險縣現線限憲陷餡羨獻鄉相香箱詳祥翔享響想向巷項象像橡削消宵蕭銷"
    "小曉孝效校笑嘯些歇協邪脅斜諧攜鞋寫泄瀉卸屑械謝心辛欣新薪信興星腥刑行形型醒姓幸性凶兄匈"
    "胸雄熊休修羞朽秀繡袖鏽須虛需徐許敘序畜緒續絮婿宣懸旋選癬炫學穴雪血勳熏尋巡旬詢循訓訊迅"
    "壓呀鴉鴨牙芽崖啞雅亞咽煙淹延嚴言岩沿炎研鹽顏掩眼演厭宴豔驗焰雁燕央揚羊陽楊洋仰養氧樣邀"
    "腰搖遙窯謠咬藥要耀爺也冶野業葉頁夜液一伊衣醫依儀夷宜姨移遺疑乙已以蟻倚椅義億憶藝議亦異"
    "役譯易疫益誼意溢毅翼因陰音姻銀引飲隱印英櫻鷹迎盈營蠅贏影映硬傭擁庸永詠泳勇湧用優憂幽悠"
    "尤由郵猶油遊友有又右幼佑誘於予餘魚娛漁愉愚與宇羽雨語玉育鬱獄浴預域欲喻寓御裕遇愈譽冤元"
    "園員圓原援源緣遠院願約月岳悅閱躍越雲勻允隕運暈韻孕雜砸災栽宰載再在咱暫贊髒葬遭糟早棗澡"
    "藻灶皂造噪燥躁則擇澤責賊怎增贈扎渣札軋閘眨榨乍炸詐摘宅窄債寨沾粘瞻斬展盞嶄占戰站棧綻章"
    "張彰樟漲掌丈仗帳杖賬脹障招昭找沼召兆趙照罩遮折哲者鍺這浙針偵珍真診枕陣振鎮震爭征掙睜蒸"
    "整正證鄭政症之支汁芝枝知織肢脂蜘執直值職植殖止只旨址紙指趾至志制治質致智置中忠終鐘腫種"
    "仲眾重州舟周洲粥軸肘帚晝皺驟朱株珠諸豬竹燭逐主煮囑矚住助注貯駐柱祝著鑄築抓爪專磚轉賺莊"
    "裝妝壯狀撞追準捉桌拙卓酌著啄琢資姿滋紫子籽字自宗綜棕蹤總縱走奏租足族阻組祖鑽嘴最罪醉尊"
    "遵昨左作坐座做"
)
# Keep strictly disjoint sets so shared CJK characters never trigger false hits
_SHARED_ST = _SIMP_ONLY & _TRAD_ONLY
SIMP_DISTINCT = _SIMP_ONLY - _SHARED_ST
TRAD_DISTINCT = _TRAD_ONLY - _SHARED_ST

YUE_MARKERS = frozenset("嘅咗啲係唔喺咁冇佢嚟嗰咩乜睇諗搵俾嘢㗎嘛囉啩喎啫咋")


def _classify_cp(cp: int) -> int:
    """Return script index 0..26, or -1 if non-letter."""
    if cp < 128:
        if 65 <= cp <= 90 or 97 <= cp <= 122:
            return 0  # Latn_ascii
        return -1
    if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF:
        return 1  # Latn_ext
    if 0x4E00 <= cp <= 0x9FFF or 0x3400 <= cp <= 0x4DBF or 0xF900 <= cp <= 0xFAFF or 0x20000 <= cp <= 0x2CEAF:
        return 2  # Han
    if 0x3040 <= cp <= 0x309F:
        return 3  # Hira
    if 0x30A0 <= cp <= 0x30FF or 0x31F0 <= cp <= 0x31FF or 0xFF66 <= cp <= 0xFF9F:
        return 4  # Kata
    if 0xAC00 <= cp <= 0xD7AF or 0x1100 <= cp <= 0x11FF or 0x3130 <= cp <= 0x318F:
        return 5  # Hang
    if 0x0400 <= cp <= 0x052F:
        return 6  # Cyrl
    if 0x0600 <= cp <= 0x06FF or 0x0750 <= cp <= 0x077F or 0x08A0 <= cp <= 0x08FF or 0xFB50 <= cp <= 0xFEFF:
        return 7  # Arab
    if 0x0900 <= cp <= 0x097F:
        return 8  # Deva
    if 0x0980 <= cp <= 0x09FF:
        return 9  # Beng
    if 0x0B80 <= cp <= 0x0BFF:
        return 10  # Taml
    if 0x0C00 <= cp <= 0x0C7F:
        return 11  # Telu
    if 0x0E00 <= cp <= 0x0E7F:
        return 12  # Thai
    if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
        return 13  # Grek
    if 0x0590 <= cp <= 0x05FF:
        return 14  # Hebr
    if 0x0530 <= cp <= 0x058F:
        return 15  # Armn
    if 0x10A0 <= cp <= 0x10FF or 0x1C90 <= cp <= 0x1CBF:
        return 16  # Geor
    if 0x1200 <= cp <= 0x137F:
        return 17  # Ethi
    if 0x1780 <= cp <= 0x17FF:
        return 18  # Khmr
    if 0x0E80 <= cp <= 0x0EFF:
        return 19  # Laoo
    if 0x1000 <= cp <= 0x109F:
        return 20  # Mymr
    if 0x0D80 <= cp <= 0x0DFF:
        return 21  # Sinh
    if 0x0A80 <= cp <= 0x0AFF:
        return 22  # Gujr
    if 0x0A00 <= cp <= 0x0A7F:
        return 23  # Guru
    if 0x0C80 <= cp <= 0x0CFF:
        return 24  # Knda
    if 0x0D00 <= cp <= 0x0D7F:
        return 25  # Mlym
    if 0x0B00 <= cp <= 0x0B7F:
        return 26  # Orya
    return -1


_LATIN_VOWELS = frozenset("aeiouyAEIOUY")
_HEX_CHARS = frozenset("0123456789abcdefABCDEF")


def extract_struct_features(text: str) -> np.ndarray:
    """Compute 50-dim float32 script + structural + noise/gibberish feature vector in one O(N) pass."""
    feats = np.zeros(D_STRUCT, dtype=np.float32)
    n = len(text)
    if n == 0:
        return feats

    # Cap scan at 1024 chars for bounded latency on very long inputs
    s = text[:1024] if n > 1024 else text
    m = len(s)

    script_counts = [0] * NUM_SCRIPTS
    digits = 0
    ws = 0
    code_p = 0
    prose_p = 0
    other_sym = 0
    upper = 0
    cased = 0
    latin_vowels = 0
    hex_chars = 0
    script_transitions = 0
    prev_script = -2

    prev_ch = ""
    cur_run = 0
    max_run = 0
    char_freq: dict[str, int] = {}
    bigram_set: set[str] = set()

    for idx_ch, ch in enumerate(s):
        char_freq[ch] = char_freq.get(ch, 0) + 1
        if idx_ch > 0:
            bigram_set.add(prev_ch + ch)
        if ch == prev_ch:
            cur_run += 1
            max_run = max(max_run, cur_run)
        else:
            prev_ch = ch
            cur_run = 1
            if max_run == 0:
                max_run = 1

        if ch in _HEX_CHARS:
            hex_chars += 1

        cp = ord(ch)
        if cp <= 32:
            if ch.isspace():
                ws += 1
            else:
                other_sym += 1
            continue
        if 48 <= cp <= 57:
            digits += 1
            continue
        sc = _classify_cp(cp)
        if sc >= 0:
            script_counts[sc] += 1
            if prev_script >= 0 and sc != prev_script and not (sc <= 1 and prev_script <= 1):
                script_transitions += 1
            prev_script = sc
            if sc == 0 and ch in _LATIN_VOWELS:
                latin_vowels += 1
            if sc <= 1 or sc == 6 or sc == 13:
                if ch.isupper():
                    upper += 1
                    cased += 1
                elif ch.islower():
                    cased += 1
        elif ch in _CODE_PUNCT:
            code_p += 1
        elif ch in _PROSE_PUNCT:
            prose_p += 1
        elif ch.isspace():
            ws += 1
        else:
            other_sym += 1

    inv_m = 1.0 / m
    for i in range(NUM_SCRIPTS):
        if script_counts[i]:
            feats[i] = script_counts[i] * inv_m

    # Structural channels (indices 27..47)
    feats[27] = digits * inv_m
    feats[28] = ws * inv_m
    feats[29] = code_p * inv_m
    feats[30] = prose_p * inv_m
    feats[31] = other_sym * inv_m
    feats[32] = (upper / cased) if cased > 0 else 0.0

    tokens = s.split()
    n_tok = len(tokens)
    digit_only_tok = 0
    punct_only_tok = 0
    sym_in_word_tok = 0
    if n_tok > 0:
        single_tok = 0
        mixed_alnum_tok = 0
        tok_len_sum = 0
        for tok in tokens:
            tl = len(tok)
            tok_len_sum += tl
            if tl == 1:
                single_tok += 1
            has_a = False
            has_d = False
            has_sym = False
            for c in tok:
                oc = ord(c)
                if 48 <= oc <= 57:
                    has_d = True
                elif (65 <= oc <= 90) or (97 <= oc <= 122) or oc >= 128:
                    has_a = True
                elif c in _CODE_PUNCT:
                    has_sym = True
            if has_a and has_d:
                mixed_alnum_tok += 1
            elif has_d and not has_a and not has_sym:
                digit_only_tok += 1
            elif not has_a and not has_d:
                punct_only_tok += 1
            if has_a and has_sym:
                sym_in_word_tok += 1
        feats[33] = single_tok / n_tok
        feats[34] = mixed_alnum_tok / n_tok
        avg_tl = tok_len_sum / n_tok
    else:
        avg_tl = 0.0

    feats[35] = max_run * inv_m

    # Normalized Shannon character entropy
    if len(char_freq) > 1:
        ent = 0.0
        for cnt in char_freq.values():
            p = cnt * inv_m
            ent -= p * math.log2(p)
        feats[36] = min(ent / 6.0, 1.5)
    else:
        feats[36] = 0.0

    feats[37] = min(math.log1p(n) / 6.0, 2.0)
    feats[38] = min(math.log1p(n_tok) / 5.0, 2.0)
    feats[39] = min(avg_tl, 20.0) / 20.0

    # Extra 10 noise / gibberish / domain / code features (indices 40..49)
    latn_total = script_counts[0] + script_counts[1]
    feats[40] = (latin_vowels / latn_total) if latn_total > 0 else 0.0
    feats[41] = len(char_freq) * inv_m
    feats[42] = (len(bigram_set) / max(1, m - 1)) if m > 1 else 0.0
    feats[43] = min(script_transitions * inv_m * 5.0, 1.0)
    feats[44] = (digit_only_tok / n_tok) if n_tok > 0 else 0.0
    feats[45] = (punct_only_tok / n_tok) if n_tok > 0 else 0.0
    feats[46] = (sym_in_word_tok / n_tok) if n_tok > 0 else 0.0
    feats[47] = hex_chars * inv_m

    # [48] Bare domain / email / identifier without spaces (e.g. `foo.bar.es`, `user@mail.cz`, `http://...`)
    bare_dom_email = 0.0
    if n_tok == 1 and m >= 4:
        tok0 = tokens[0]
        if "@" in tok0 and "." in tok0.split("@", 1)[-1]:
            bare_dom_email = 1.0
        elif "." in tok0 and not tok0.endswith(".") and not tok0.startswith("."):
            parts = tok0.split(".")
            tld = parts[-1].rstrip("/?#,;:")
            if len(parts) >= 2 and 2 <= len(tld) <= 6 and tld.isascii() and tld.isalpha() and len(parts[0]) >= 2:
                bare_dom_email = 1.0
        elif "://" in tok0 or tok0.startswith(("/", "\\", "C:\\", "c:\\")):
            bare_dom_email = 1.0
    elif n_tok > 1:
        dom_hits = sum(
            1
            for t in tokens
            if ("@" in t and "." in t) or "://" in t or (t.count(".") >= 2 and len(t) >= 8)
        )
        bare_dom_email = dom_hits / n_tok
    feats[48] = bare_dom_email

    # [49] Short alphanumeric code / license plate / date pattern (e.g. `4YR 531`, `ADH 882`, `03-04-2004`)
    short_code = 0.0
    if m <= 24:
        if digits >= 2 and latn_total == 0 and (code_p + prose_p) >= 1:
            short_code = 1.0  # pure date/phone/version/IP fragment
        elif (
            digits >= 2
            and latn_total >= 1
            and n_tok <= 3
            and ((upper / max(1, cased)) >= 0.70 or (digits / max(1, digits + latn_total)) >= 0.35)
        ):
            short_code = 1.0
    feats[49] = short_code
    return feats


def script_counts_quick(text: str) -> tuple[list[int], int, int]:
    """Return (script_counts[27], total_letters, max_char_run)."""
    counts = [0] * NUM_SCRIPTS
    total_letters = 0
    prev = ""
    run = 0
    max_run = 0
    for ch in text:
        if ch == prev:
            run += 1
            max_run = max(max_run, run)
        else:
            prev = ch
            run = 1
            if max_run == 0:
                max_run = 1
        sc = _classify_cp(ord(ch))
        if sc >= 0:
            counts[sc] += 1
            total_letters += 1
    return counts, total_letters, max_run


def passes_native_purity(text: str, label: str, *, strict_web: bool = False) -> bool:
    """Validate that a candidate training line matches its declared native language/script.

    Filters out web crawl spam (e.g. 'FFFFFFFF', URLs, HTML), wrong-script leaks,
    and Simplified/Traditional CJK cross-contamination.
    """
    s = text.strip()
    n = len(s)
    if n < 2:
        return False

    low = s.lower()
    if strict_web:
        if n < 6:
            return False
        if "http://" in low or "https://" in low or "www." in low or "<html" in low or "</div" in low:
            return False

    counts, total_letters, max_run = script_counts_quick(s)
    if total_letters < 2:
        return False
    if n >= 12 and (max_run / n) > 0.35:
        return False
    if n >= 20:
        uniq = len(Counter(s))
        if uniq <= 4:
            return False
    if total_letters / n < 0.35:
        return False

    _, script = label.split("_", 1)

    if script == "Latn":
        latn = counts[0] + counts[1]
        return (latn / total_letters) >= 0.70

    if label == "zho_Hans":
        han = counts[2]
        if (han / total_letters) < 0.65:
            return False
        if (counts[3] + counts[4] + counts[5]) > 0:
            return False
        simp = sum(1 for c in s if c in SIMP_DISTINCT)
        trad = sum(1 for c in s if c in TRAD_DISTINCT)
        return not (trad >= 2 and trad > simp)

    if label == "zho_Hant":
        han = counts[2]
        if (han / total_letters) < 0.65:
            return False
        if (counts[3] + counts[4] + counts[5]) > 0:
            return False
        simp = sum(1 for c in s if c in SIMP_DISTINCT)
        trad = sum(1 for c in s if c in TRAD_DISTINCT)
        if simp >= 2 and simp > trad:
            return False
        # Require at least one Traditional indicator on longer web text to separate from Hans
        return not (strict_web and n >= 25 and trad == 0 and simp == 0)

    if label == "yue_Hant":
        han = counts[2]
        if (han / total_letters) < 0.55:
            return False
        if (counts[3] + counts[4] + counts[5]) > 0:
            return False
        simp = sum(1 for c in s if c in SIMP_DISTINCT)
        trad = sum(1 for c in s if c in TRAD_DISTINCT)
        if simp >= 2 and simp > trad:
            return False
        # Cantonese web crawls contain significant Mandarin noise; require Cantonese markers
        return not (strict_web and not any(c in YUE_MARKERS for c in s))

    if script == "Jpan":
        jp = counts[2] + counts[3] + counts[4]
        if (jp / total_letters) < 0.65:
            return False
        if counts[5] > 0:
            return False
        return not (strict_web and n >= 12 and (counts[3] + counts[4]) == 0)

    idx = SCRIPT_TAG_TO_IDX.get(script)
    if idx is not None:
        if (counts[idx] / total_letters) < 0.70:
            return False
        # Prevent legacy Arabic-encoded (ي/ك/ة) lines from contaminating Persian (ی/ک) web/OPUS data
        if label == "fas_Arab":
            has_ar_only = ("ي" in s) or ("ك" in s) or ("ة" in s)
            has_fa_only = ("ی" in s) or ("ک" in s) or ("پ" in s) or ("چ" in s) or ("گ" in s) or ("ژ" in s)
            if has_ar_only and not has_fa_only:
                return False
        return True

    return True

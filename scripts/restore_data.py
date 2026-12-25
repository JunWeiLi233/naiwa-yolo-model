"""Make training pictures for the restore model: clean picture in, damaged copy with a watermark out.

The watermarks copy the layout of the ones people upload (小红书, 抖音, 微博, bilibili, 知乎, 豆包AI生成, ...).
Meme captions are drawn on the clean picture too, so the model learns to keep them.

usage: restore_data.py LIST.json OUT.jpg       draws a sheet of examples; LIST.json is a list of clean pictures
"""
import io, json, random, sys
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFilter, ImageFont

FONTS = [  # (file, face numbers): Chinese fonts of macOS, Linux and Windows; the ones that exist are used
    ("/System/Library/Fonts/Hiragino Sans GB.ttc", (0, 2)), ("/System/Library/Fonts/STHeiti Medium.ttc", (0, 1)),
    ("/System/Library/Fonts/STHeiti Light.ttc", (0, 1)), ("/System/Library/Fonts/Supplemental/Songti.ttc", (0, 1, 3)),
    ("/System/Library/Fonts/Supplemental/Arial Unicode.ttf", (0,)),
    ("/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc", (2,)), ("/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc", (2,)),
    ("C:/Windows/Fonts/msyh.ttc", (0,)), ("C:/Windows/Fonts/msyhbd.ttc", (0,)), ("C:/Windows/Fonts/simhei.ttf", (0,)),
]
for p in Path("/System/Library/AssetsV2/com_apple_MobileAsset_Font8").glob("*/AssetData/PingFang.ttc") if sys.platform == "darwin" else []:
    FONTS += [(str(p), tuple(range(0, 18, 2)))] * 3
FACES = [(f, i) for f, ix in FONTS if Path(f).exists() for i in ix]
HAN = [bytes([a, b]).decode("gb2312") for a in range(0xB0, 0xD7) for b in range(0xA1, 0xFF)]  # the 3,700 common characters
COMMON = "的一是不了在人有我他这个们中来上大为和国地到以说时要就出会可也你对生能而子那得于着下自之年过发后作里用道行所然家种事成方多经么去法学如都同现当没动面起看定天分还进好小部其些主样理心她本前开但因只从想实日军者意无力它与长把机十民第公此已工使情明性知全三又关点正业外将两高间由问很最重并物手应战向头文体政美相见被利什二等产或新己制身果加西斯月话合回特代内信表化老给世位次度门任常先海通教儿原东声提立及比员解水名真论处走义各入几口认条平系气题活尔更别打女变四神总何电数安少报才结反受目太量再感建务做接必场件计管期市直德资命山金指克许统区保至队形社便空决治展马科司五基眼书非则听白却界达光放强即像难且权思王象完设式色路记南品住告类求据程北边死张该交规万取拉格望觉术领共确传师观清今切院让识候带导争运笑飞风步改收根干造言联持组每济车亲极林服快办议往元英士证近失转夫令准布始怎呢存未远叫台单影具罗字爱击流备兵连调深商算质团集百需价花党华城石级整府离况亚请技际约示复病息究线似官火断精满支视消越器容照须九增研写称企八功吗包片史委乎查轻易早曾除农找装广显吧阿李标谈吃图念六引历首医局突专费号尽另周较注语仅考落青随选列武红响虽推势参希古众构房半节土投某案黑维革划敌致陈律足态护七兴派孩验责营星够章音跟志底站严巴例防族供效续施留讲型料终答紧黄绝奇察母京段依批群项故按河米围江织害斗双境客纪采举杀攻父苏密低朝友诉止细愿千值仍男钱破网热助倒育属坐帝限船脸职速刻乐否刚威毛状率甚独球般普怕弹校苦创假久错承印晚兰试股拿脑预谁益阳若哪微尼继送急血惊伤素药适波夜省初喜卫源食险待述陆习置居劳财环排福纳欢雷警获模充负云停木游龙树疑层冷洲冲射略范竟句室异激汉村哈策演简卡罪判担州静退既衣您宗积余痛检差富灵协角占配征修皮挥胜降阶审沉坚善妈刘读啊超免压银买皇养伊怀执副乱抗犯追帮宣佛岁航优怪香著田铁控税左右份穿艺背阵草脚概恶块顿敢守酒岛托央户烈洋哥索胡款靠评版宝座释景顾弟登货互付伯慢欧换闻危忙核暗姐介坏讨丽良序升监临亮露永呼味野架域沙掉括舰鱼杂误湾吉减编楚肯测败屋跑梦散温困剑渐封救贵枪缺楼县尚毫移娘朋画班智亦耳恩短掌恐遗固席松秘谢鲁遇康虑幸均销钟诗藏赶剧票损忽巨炮旧端探湖录叶春乡附吸予礼港雨呀板庭妇归睛饭额含顺输摇招婚脱补谓督毒油疗旅泽材灭逐莫笔亡鲜词圣择寻厂睡博勒烟授诺伦岸奥唐卖俄炸载洛健堂旁宫喝借君禁阴园谋宋避抓荣姑孙逃牙束跳顶玉镇雪午练迫爷篇肉嘴馆遍凡础洞卷坦牛宁纸诸训私庄祖丝翻暴森塔默握戏隐熟骨访弱蒙歌店鬼软典欲萨伙遭盘爸扩盖弄雄稳忘亿刺拥徒姆杨齐赛趣曲刀床迎冰虚玩析窗醒妻透购替塞努休虎扬途侵刑绿兄迅套贸毕唯谷轮库迹尤竞街促延震弃甲伟麻川申缓潜闪售灯针哲络抵朱埃抱鼓植纯夏忍页杰筑折郑贝尊吴秀混臣雅振染盛怒舞圆搞狂措姓残秋培迷诚宽宇猛摆梅毁伸摩盟末乃悲拍丁赵硬麦蒋操耶阻订彩抽赞魔纷沿喊违妹浪汇币丰蓝殊献桌啦瓦莱援译夺汽烧距裁偏符勇触课敬哭懂墙袭召罚侠厅拜巧侧韩冒债曼融惯享戴童犹乘挂奖绍厚纵障讯涉彻刊丈爆乌役描洗玛患妙镜唱烦签仙彼弗症仿倾牌陷鸟轰咱菜闭奋庆撤泪茶疾缘播朗杜奶季丹狗尾仪偷奔珠虫驻孔宜艾桥淡翼恨繁寒伴叹旦愈潮粮缩罢聚径恰挑袋灰捕徐珍幕映裂泰隔启尖忠累炎暂估泛荒偿横拒瑞忆孤鼻闹羊呆厉衡胞零穷舍码赫婆魂灾洪腿胆津俗辩胸晓劲贫仁偶辑邦恢赖圈摸仰润堆碰艇稍迟辆废净凶署壁御奉旋冬矿抬蛋晨伏吹鸡倍糊秦盾杯租骑乏隆诊奴摄丧污渡旗甘耐凭扎抢绪粗肩梁幻菲皆碎宙叔岩荡综爬荷悉蒂返井壮薄悄扫敏碍殖详迪矛霍允幅撒剩凯颗骂赏液番箱贴漫酸郎腰舒眉忧浮辛恋餐吓挺励辞艘键伍峰尺昨黎辈贯侦滑券崇扰宪绕趋慈乔阅汗枝拖墨胁插箭腊粉泥氏彭拔骗凤慧媒佩愤扑龄驱惜豪掩兼跃尸肃帕驶堡届欣惠册储飘桑闲惨洁踪勃宾频仇磨递邪撞拟滚奏巡颜剂绩贡疯坡瞧截燃焦殿伪柳锁逼颇昏劝呈搜勤戒驾漂饮曹朵仔柔俩孟腐幼践籍牧凉牲佳娜浓芳稿竹腹跌逻垂遵脉貌柏狱猜怜惑陶兽帐饰贷昌叙躺钢沟寄扶铺邓寿惧询汤盗肥尝匆辉奈扣廷澳嘛董迁凝慰厌脏腾幽怨鞋丢埋泉涌辖躲晋紫艰魏吾慌祝邮吐狠鉴曰械咬邻赤挤弯椅陪割揭韦悟聪雾锋梯猫祥阔誉筹丛牵鸣沈阁穆屈旨袖猎臂蛇贺柱抛鼠瑟戈牢逊迈欺吨琴衰瓶恼燕仲诱狼池疼卢仗冠粒遥吕玄尘冯抚浅敦纠钻晶岂峡苍喷耗凌敲菌赔涂粹扁亏寂煤熊恭湿循暖糖赋抑秩帽哀宿踏烂袁侯抖夹昆肝擦猪炼恒慎搬纽纹玻渔磁铜齿跨押怖漠疲叛遣兹祭醉拳弥斜档稀捷肤疫肿豆削岗晃吞宏癌肚隶履涨耀扭坛拨沃绘伐堪仆郭牺歼墓雇廉契拼惩捉覆刷劫嫌瓜歇雕闷乳串娃缴唤赢莲霸桃妥瘦搭赴岳嘉舱俊址庞耕锐缝悔邀玲惟斥宅添挖呵讼氧浩羽斤酷掠妖祸侍乙妨贪挣汪尿莉悬唇翰仓轨枚盐览傅帅庙芬屏寺胖璃愚滴疏萧姿颤丑劣柯寸扔盯辱匹俱辨饿蜂哦腔郁溃谨糟葛苗肠忌溜鸿爵鹏鹰笼丘桂滋聊挡纲肌茨壳痕碗穴膀卓贤卧膜毅锦欠哩函茫昂薛皱夸豫胃舌剥傲拾窝睁携陵哼棉晴铃填饲渴吻扮逆脆喘罩卜炉柴愉绳胎蓄眠竭喂傻慕浑奸扇柜悦拦诞饱乾泡贼亭夕爹酬儒姻卵氛泄杆挨僧蜜吟猩遂狭肖甜霞驳裕顽於摘矮秒卿畜咽披辅勾盆疆赌塑畏吵囊嗯泊肺骤缠冈羞瞪吊贾漏斑涛悠鹿俘锡卑葬铭滩嫁催璇翅盒蛮矣潘歧赐鲍锅廊拆灌勉盲宰佐啥胀扯禧辽抹筒棋裤唉朴咐孕誓喉妄拘链驰栏逝窃艳臭纤玑棵趁匠盈翁愁瞬婴孝颈倘浙谅蔽畅赠妮莎尉冻跪闯葡後厨鸭颠遮谊圳吁仑辟瘤嫂陀框谭亨钦庸歉芝吼甫衫摊宴嘱衷娇陕矩浦讶耸裸碧摧薪淋耻胶屠鹅饥盼脖虹翠崩账萍逢赚撑翔倡绵猴枯巫昭怔渊凑溪蠢禅阐旺寓藤匪伞碑挪琼脂谎慨菩萄狮掘抄岭晕逮砍掏狄晰罕挽脾舟痴蔡剪脊弓懒叉拐喃僚捐姊骚拓歪粘柄坑陌窄湘兆崖骄刹鞭芒筋聘钩棍嚷腺弦焰耍俯厘愣厦恳饶钉寡憾摔叠惹喻谱愧煌徽溶坠煞巾滥洒堵瓷咒姨棒郡浴媚稣淮哎屁漆淫巢吩撰啸滞玫硕钓蝶膝姚茂躯吏猿寨恕渠戚辰舶颁惶狐讽笨袍嘲啡泼衔倦涵雀旬僵撕肢垄夷逸茅侨舆窑涅蒲谦杭噢弊勋刮郊凄捧浸砖鼎篮蒸饼亩肾陡爪兔殷贞荐哑炭坟眨搏咳拢舅昧擅爽咖搁禄雌哨巩绢螺裹昔轩谬谍龟媳姜瞎冤鸦蓬巷琳栽沾诈斋瞒彪厄咨纺罐桶壤糕颂膨谐垒咕隙辣绑宠嘿兑霉挫稽辐乞纱裙嘻哇绣杖塘衍轴攀膊譬斌祈踢肆坎轿棚泣屡躁邱凰溢椎砸趟帘帆栖窜丸斩堤塌贩厢掀喀乖谜捏阎滨虏匙芦苹卸沼钥株祷剖熙哗劈怯棠胳桩瑰娱娶沫嗓蹲焚淘嫩韵衬匈钧竖峻豹捞菊鄙魄兜哄颖镑屑蚁壶怡渗秃迦旱哟咸焉谴宛稻铸锻伽詹毙恍贬烛骇芯汁桓坊驴朽靖佣汝碌迄冀荆崔雁绅珊榜诵傍彦醇笛禽勿娟瞄幢寇睹贿踩霆呜拱妃蔑谕缚诡篷淹腕煮倩卒勘馨逗甸贱炒灿敞蜡囚栗辜垫妒魁谣寞蜀甩涯枕丐泳奎泌逾叮黛燥掷藉枢憎鲸弘倚侮藩拂鹤蚀浆芙垃烤晒霜剿蕴圾绸屿氢驼妆捆铅逛淑榴丙痒钞蹄犬躬昼藻蛛褐颊奠募耽蹈陋侣魅岚侄虐堕陛莹荫狡阀绞膏垮茎缅喇绒搅凳梭丫姬诏钮棺耿缔懈嫉灶匀嗣鸽澡凿纬沸畴刃遏烁嗅叭熬瞥骸奢拙栋毯桐砂莽泻坪梳杉晤稚蔬蝇捣顷麽尴镖诧尬硫嚼羡沦沪旷彬芽狸冥碳咧惕暑咯萝汹腥窥俺潭崎麟捡拯厥澄萎哉涡滔暇溯鳞酿茵愕瞅暮衙诫斧兮焕棕佑嘶妓喧蓉删樱伺嗡娥梢坝蚕敷澜杏绥冶庇挠搂倏聂婉噪稼鳍菱盏匿吱寝揽髓秉哺矢啪帜邵嗽挟缸揉腻驯缆晌瘫贮觅朦僻隋蔓咋嵌虔畔琐碟涩胧嘟蹦冢浏裔襟叨诀旭虾簿啤擒枣嘎苑牟呕骆凸熄兀喔裳凹赎屯膛浇灼裘砰棘橡碱聋姥瑜毋娅沮萌俏黯撇粪粟尹苟癫蚂禹廖俭帖煎缕窦簇棱叩呐瑶墅莺烫蛙歹伶葱哮眩坤廓讳啼乍瓣矫跋枉梗厕琢讥釉窟敛轼庐胚呻绰扼懿炯竿慷虞锤栓桨蚊磅孽惭戳禀鄂馈垣溅咚钙礁彰豁眯磷雯墟迂瞻颅琉悼蝴拣渺眷悯汰慑婶斐嘘镶炕宦趴绷窘襄珀嚣拚酌浊毓撼嗜扛峭磕翘槽淌栅颓熏瑛颐忖"
PLAIN = ("AI生成", "图片由AI生成", "内容由AI生成", "豆包AI生成", "千问AI生成", "即梦AI", "可灵AI", "通义AI生成", "文心一言", "元宝AI生成", "海螺AI", "Kling AI", "Gemini AI",
         "表情包大全", "原创勿搬", "禁止转载", "仅供欣赏", "版权所有", "GIF动图制作", "美图秀秀", "剪映", "快手", "西瓜视频", "百度贴吧", "堆糖", "LOFTER", "表情广场", "搜狗表情")


@lru_cache(4096)
def font(face, size):
    return ImageFont.truetype(face[0], size, index=face[1])


def digits(r):
    s = "".join(r.choice("0123456789") for _ in range(r.randint(8, 11)))
    return s if r.random() < 0.85 else "".join(r.choice("abcdefghijklmnopqrstuvwxyzABCXYZ_0123456789") for _ in range(r.randint(6, 12)))


def name(r):
    k = r.random()
    if k < 0.75: return "".join(r.choice(COMMON if r.random() < 0.85 else HAN) for _ in range(r.randint(2, 8)))
    s = "".join(r.choice("abcdefghijklmnoprstuvwyz") for _ in range(r.randint(3, 10)))
    return s.capitalize() if k < 0.88 else s + str(r.randint(0, 999))


def text_mask(text, face, size, stroke=0):
    """The text as a gray picture, 255 where the ink is."""
    f = font(face, max(size, 5))
    x0, y0, x1, y1 = f.getbbox(text, stroke_width=stroke)
    im = Image.new("L", (max(x1 - x0, 1) + 2, max(y1 - y0, 1) + 2))
    ImageDraw.Draw(im).text((1 - x0, 1 - y0), text, font=f, fill=255, stroke_width=stroke, stroke_fill=255)
    return im


def logo(kind, h):
    """Rough platform signs as a gray picture of height h."""
    k = 4; s = max(h, 6) * k
    im = Image.new("L", (s, s)); d = ImageDraw.Draw(im); w = s // 8
    if kind == "note":  # 抖音
        d.ellipse((s * .14, s * .42, s * .66, s * .96), outline=255, width=int(s * .16))
        d.rectangle((s * .5, s * .04, s * .66, s * .7), fill=255)
        d.pieslice((s * .5, -s * .28, s * 1.06, s * .38), 25, 175, fill=255); d.pieslice((s * .66, -s * .3, s * 1.06, s * .2), 0, 180, fill=0)
    elif kind == "eye":  # 微博
        d.ellipse((s * .02, s * .34, s * .8, s * .94), outline=255, width=w); d.ellipse((s * .24, s * .46, s * .58, s * .82), fill=255); d.ellipse((s * .32, s * .56, s * .44, s * .7), fill=0)
        d.arc((s * .48, s * .02, s * .98, s * .5), 260, 40, fill=255, width=w); d.arc((s * .56, s * .16, s * .84, s * .42), 260, 40, fill=255, width=w * 2 // 3)
    elif kind == "star":  # Gemini
        c = s / 2; t = np.linspace(0, np.pi / 2, 24)
        q = [(1 - np.sin(t)), (1 - np.cos(t))]; pts = []
        for a, b in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
            seg = [(c + a * x * c, c + b * y * c) for x, y in zip(*q)]
            pts += seg if a * b > 0 else seg[::-1]
        d.polygon(pts, fill=255)
    elif kind == "tv":  # bilibili
        d.rounded_rectangle((s * .04, s * .26, s * .96, s * .92), s // 6, outline=255, width=w); d.line((s * .3, s * .04, s * .44, s * .26), fill=255, width=w); d.line((s * .7, s * .04, s * .56, s * .26), fill=255, width=w)
        d.line((s * .32, s * .5, s * .32, s * .66), fill=255, width=w); d.line((s * .68, s * .5, s * .68, s * .66), fill=255, width=w)
    else:  # some app icon: a rounded square or disc with holes
        (d.ellipse if kind == "disc" else lambda b, fill: d.rounded_rectangle(b, s // 5, fill=fill))((0, 0, s - 1, s - 1), fill=255)
        r = random.Random(h); [d.ellipse((x := r.uniform(.15, .6) * s, y := r.uniform(.15, .6) * s, x + s * .25, y + s * .25), fill=0) for _ in range(2)]
    return im.resize((max(h, 6),) * 2, Image.LANCZOS)


def row(parts, gap):
    """Put gray pictures next to each other, centred vertically."""
    h = max(p.height for p in parts); im = Image.new("L", (sum(p.width for p in parts) + gap * (len(parts) - 1), h)); x = 0
    for p in parts: im.paste(p, (x, (h - p.height) // 2)); x += p.width + gap
    return im


def corner(r, W, H, w, h, where, mx=None, my=None):
    mx = int(W * r.uniform(.005, .05)) if mx is None else mx; my = int(W * r.uniform(.005, .05)) if my is None else my
    x = {"l": mx, "r": W - w - mx, "c": (W - w) // 2 + int(W * r.uniform(-.06, .06))}[where[1]]
    y = {"t": my, "b": H - h - my, "m": int(H * r.uniform(.3, .7))}[where[0]]
    return x, y


def watermark(r, W, H):
    """A random watermark for a W x H picture: ink (float 0..1, H x W), colour, opacity, shadow strength."""
    ink = Image.new("L", (W, H)); face = r.choice(FACES); u = min(W, H * 1.5) * r.uniform(.8, 1.45)
    kind = r.choices(["xhs", "douyin", "ai", "weibo", "bili", "zhihu", "plain", "star", "tile", "icon"], [26, 20, 14, 9, 7, 5, 7, 4, 4, 4])[0]
    opacity, shadow, white = r.uniform(.45, .95), r.choice([0, 0, r.uniform(.1, .5)]), r.random() < .93
    put = lambda m, xy: ink.paste(255, xy, m)
    if kind == "xhs":
        em = max(int(u * .0215), 6); t = text_mask(r.choice(["小红书号：", "小红书号：", "小红书号: ", "rednote ID: "]) + digits(r), face, em)
        pw, ph = int(em * 3.5), int(em * 1.7); k = 4
        pill = Image.new("L", (pw * k, ph * k)); ImageDraw.Draw(pill).rounded_rectangle((0, 0, pw * k - 1, ph * k - 1), ph * k // 2, fill=255)
        p = text_mask("小红书" if r.random() < .9 else "rednote", r.choice(FACES), int(em * 1.0 * k), 2 if r.random() < .6 else 0); p.thumbnail((int(pw * k * .8), int(ph * k * .72)))
        pill.paste(0, ((pill.width - p.width) // 2, (pill.height - p.height) // 2), p); pill = pill.resize((pw, ph), Image.LANCZOS)
        gap = int(em * r.uniform(.4, .9)); w, h = max(t.width, pw), t.height + gap + ph
        side = "r" if r.random() < .9 else "l"; x, y = corner(r, W, H, w, h, "b" + side)
        ax = (lambda q: x + w - q) if side == "r" else (lambda q: x)
        if r.random() < .93: put(pill, (ax(pw), y))
        if r.random() < .93: put(t, (ax(t.width), y + ph + gap))
        opacity = r.uniform(.45, .9)
    elif kind in ("douyin", "weibo", "zhihu", "bili", "plain", "ai", "icon"):
        em = max(int(u * r.uniform(.024, .042)), 6); where = r.choices(["br", "bc", "bl", "tl", "tr"], [55, 12, 12, 12, 9])[0]; parts = []
        if kind == "douyin":
            where = r.choices(["bc", "br", "bl", "tl", "tr"], [50, 20, 10, 15, 5])[0]; em = max(int(u * r.uniform(.024, .036)), 6)
            if r.random() < .8: parts = [logo("note", int(em * r.uniform(1.1, 1.5))), text_mask(r.choice(["抖音号：", "抖音号: "]) + digits(r), face, em)]
            else:  # large logo with the number under it, as in saved videos
                a = row([logo("note", int(em * 1.8)), text_mask("抖音", face, int(em * 1.6), 1)], em // 3); b = text_mask("抖音号：" + digits(r), face, em); m = Image.new("L", (max(a.width, b.width), a.height + b.height + em // 2))
                m.paste(a, (0, 0)); m.paste(b, (0, a.height + em // 2)); parts = [m]
        elif kind == "weibo": parts = [logo("eye", int(em * 1.35)), text_mask("@" + name(r), face, em)]
        elif kind == "zhihu": parts = [text_mask(r.choice(["知乎 @", "头条 @", "公众号 · ", "公众号：", "视频号 · ", "快手 @", "B站 @", "@", "©", "搜狐号@"]) + name(r), face, em)]
        elif kind == "bili":
            where = r.choices(["tr", "tl", "br", "bl"], [40, 40, 10, 10])[0]; b = text_mask("bilibili", face, int(em * 1.3), r.choice([0, 1])); parts = [b]
            if r.random() < .6: parts.insert(0, text_mask(name(r), face, em))
            if r.random() < .3: parts.insert(0, logo("tv", int(em * 1.4)))
        elif kind == "ai": parts = [text_mask(r.choice(PLAIN[:13] + ("豆包AI生成",) * 8), face, int(em * .9), r.choice([0, 0, 1])) ]
        elif kind == "icon": parts = [logo(r.choice(["disc", "square", "tv", "note", "eye"]), int(em * r.uniform(1.5, 2.6)))] + ([text_mask(r.choice(PLAIN), face, em, r.choice([0, 1]))] if r.random() < .7 else [])
        else: parts = [text_mask(r.choice(PLAIN) if r.random() < .7 else f"www.{name(r)[:8]}.com", face, em)]
        m = row(parts, max(em // 4, 1))
        if m.width > W * .95: m = m.resize((int(W * .95), max(int(m.height * W * .95 / m.width), 4)), Image.LANCZOS)
        put(m, corner(r, W, H, m.width, m.height, where))
    elif kind == "star":
        s = int(u * r.uniform(.04, .09)); put(logo("star", s), corner(r, W, H, s, s, "br", int(W * r.uniform(.03, .08)), int(W * r.uniform(.03, .08)))); opacity = r.uniform(.3, .8)
    else:  # the same faint text all over the picture
        em = max(int(u * r.uniform(.03, .055)), 8); m = text_mask(r.choice(["@" + name(r), name(r), r.choice(PLAIN)]), face, em).rotate(r.choice([0, 20, 30, 45, -30]), expand=True, resample=Image.BICUBIC)
        dx, dy = int(m.width * r.uniform(1.3, 2.2)), int(m.height * r.uniform(1.5, 3)) + em; opacity = r.uniform(.15, .5)
        for i, y in enumerate(range(-r.randint(0, dy), H, dy)):
            for x in range(-r.randint(0, 9) - i % 2 * dx // 2, W, dx): put(m, (x, y))
    colour = np.array([255, 255, 255] if white else r.choice([[0, 0, 0], [90, 90, 90], [160, 160, 160]]), np.float32) - (r.uniform(0, 35) if white else 0)
    return np.asarray(ink, np.float32) / 255, colour, opacity, shadow


def stamp(r, a):
    """Draw a watermark on the float picture a. Returns the picture and how strongly each pixel changed (0..1)."""
    H, W = a.shape[:2]; ink, colour, opacity, shadow = watermark(r, W, H)
    out, total = a, ink * opacity
    if shadow:
        o = max(W // 500, 1); s = np.roll(cv2.GaussianBlur(ink, (0, 0), max(W * r.uniform(.0006, .003), .4)), (o, o if r.random() < .7 else 0), (0, 1)) * shadow
        out = out * (1 - s[..., None]); total = 1 - (1 - total) * (1 - s)
    m = (ink * opacity)[..., None]
    return out * (1 - m) + colour * m, total


EMOJI = "/System/Library/Fonts/Apple Color Emoji.ttc"


def emoji(r, size):
    im = Image.new("RGBA", (170, 170)); ImageDraw.Draw(im).text((5, 5), r.choice("😠😡🤬😭😂😅😎🥺😈👿🤡😱😴🤔😘😊😬🥵🥶🤯💩👍🙏🔥❤"), font=ImageFont.truetype(EMOJI, 160), embedded_color=True)
    return im.resize((size, size), Image.LANCZOS)


def banner(r, im):
    """The 切换...模式 kind of caption: a bar along the bottom with large text and an emoji. Platforms print their mark on top of it."""
    W, H = im.size; d = ImageDraw.Draw(im); text = r.choice(["切换" + name(r)[:3] + "模式", "切换" + name(r)[:2] + "形态", "".join(r.choice(COMMON) for _ in range(r.randint(4, 8)))]); face = r.choice(FACES)
    smile = Path(EMOJI).exists() and r.random() < .75; size = int(W * r.uniform(.8, .97) / (len(text) + 1.15 * smile)); size = min(size, int(W * .17)); f = font(face, max(size, 9)); bar = int(size * r.uniform(1.15, 1.6))
    y = H - bar - int(W * r.uniform(0, .04)); m = int(W * r.choice([0, 0, r.uniform(0, .05)])); fill = tuple(int(v) for v in np.random.default_rng(r.getrandbits(32)).choice([[200, 22, 29], [215, 35, 43], [91, 46, 166], [31, 134, 214], [216, 168, 0], [30, 30, 20], [230, 30, 120], [30, 160, 70], [240, 90, 20]]))
    d.rounded_rectangle((m, y, W - m, y + bar), r.choice([0, 0, size * .25]), fill=fill); w = d.textlength(text, font=f) + 1.15 * size * smile; x = (W - w) / 2
    d.text((x, y + (bar - size * 1.12) / 2), text, font=f, fill="#fff", stroke_width=r.choice([0, 0, max(size // 22, 1)]), stroke_fill=r.choice(["#000", "#fff"]))
    if smile: e = emoji(r, int(size * 1.05)); im.paste(e, (int(x + w - size * 1.05), y + (bar - size) // 2), e)
    return im


def plain(r, im, text, face, size, x, y):
    """White (or light) text without an outline, one to four lines. It differs from a watermark by its size and by being solid."""
    W, H = im.size; lines = [text]
    if r.random() < .3:
        lines = [name(r) + (digits(r)[:r.randint(1, 8)] if r.random() < .25 else "") for _ in range(r.randint(2, 4))]
        size = int(min(size, W * .1, W * .9 / max(map(len, lines)))); y = min(y, H - size * 1.5 * len(lines))
        if r.random() < .5: y = H * r.uniform(.25, .5)
    f = font(face, max(size, 9)); bold = r.choice([0, 0, max(size // 40, 1), max(size // 24, 1)]); ink = Image.new("L", im.size); d = ImageDraw.Draw(ink)
    for i, t in enumerate(lines): d.text(((W - d.textlength(t, font=f)) / 2 if len(lines) > 1 else x, y + i * size * 1.45), t, font=f, fill=255, stroke_width=bold)
    if r.random() < .5:  # a soft shadow
        o = max(size // 30, 1); im.paste((0, 0, 0), (o, o), ink.filter(ImageFilter.GaussianBlur(size * r.uniform(.02, .08))).point(lambda v, k=r.uniform(.3, .8): int(v * k)))
    im.paste(r.choice([(255, 255, 255)] * 5 + [(255, 250, 235), (255, 225, 77), (240, 240, 240)]), (0, 0), ink)
    return im


def caption(r, im):
    """Draw a meme caption on the clean picture: this is content, and must survive."""
    if r.random() < .35: return banner(r, im)
    W, H = im.size; d = ImageDraw.Draw(im); face = r.choice(FACES)
    n = r.randint(2, 11); text = "切换" + name(r)[:3] + "模式" if r.random() < .15 else "".join(r.choice(COMMON) for _ in range(n)) + r.choice(["", "", "！", "？", "..."])
    if r.random() < .1: text = " ".join(name(r) for _ in range(2))
    size = int(min(W * r.uniform(.055, .17), W * .94 / max(len(text), 1))); f = font(face, max(size, 9)); w = d.textlength(text, font=f)
    x = (W - w) / 2 if r.random() < .75 else r.uniform(0, max(W - w, 1)); y = r.choices([H - size * r.uniform(1.15, 1.9), size * r.uniform(.05, .6), r.uniform(0, max(H - size, 1))], [65, 22, 13])[0]
    if r.random() < .4: return plain(r, im, text, face, size, x, y)
    style = r.random(); colours = ["#fff", "#fff", "#000", "#ffe14d", "#e8262b", "#2b62e0", "#e645b6"]; fill = r.choice(colours)
    if style < .4:  # a coloured bar behind the text
        bar = r.choice(["#c8161d", "#d7232b", "#5b2ea6", "#1f86d6", "#d8a800", "#111", "#fff", "#1c9c4b"]); p = size * r.uniform(.1, .3); full = r.random() < .5
        d.rounded_rectangle((0 if full else x - p, y - p * .5, W if full else x + w + p, y + size * 1.2 + p * .5), 0 if full else r.choice([0, size * .25]), fill=bar)
        d.text((x, y), text, font=f, fill="#000" if bar == "#fff" else "#fff", stroke_width=r.choice([0, 0, max(size // 25, 1)]), stroke_fill="#fff" if bar != "#fff" else "#000")
    elif style < .8: d.text((x, y), text, font=f, fill=fill, stroke_width=max(int(size * r.uniform(.05, .11)), 1), stroke_fill="#fff" if fill == "#000" else r.choice(["#000", "#000", "#fff"]) if fill != "#fff" else "#000")
    else: d.text((x, y), text, font=f, fill=r.choice(["#000", "#222", fill if fill != "#fff" else "#000"]))
    return im


FILTERS = [cv2.INTER_AREA, cv2.INTER_AREA, cv2.INTER_LINEAR, cv2.INTER_CUBIC, cv2.INTER_LANCZOS4]


def jpeg(r, a, lo, hi):
    q = [int(cv2.IMWRITE_JPEG_QUALITY), r.randint(lo, hi)]
    if r.random() < .3: q += [int(cv2.IMWRITE_JPEG_SAMPLING_FACTOR), cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444]
    return cv2.imdecode(cv2.imencode(".jpg", a[..., ::-1], q)[1], 1)[..., ::-1]


def u8(a): return np.clip(a + .5, 0, 255).astype(np.uint8)


def smear(r, a):
    """The "beauty" filters of phone apps: fine texture is wiped away, large edges stay."""
    a = u8(a)
    if r.random() < .3: return cv2.medianBlur(a, r.choice([3, 5])).astype(np.float32)
    for _ in range(r.randint(1, 2)): a = cv2.bilateralFilter(a, r.choice([5, 7, 9]), r.uniform(20, 70), r.uniform(2, 6))
    return a.astype(np.float32)


def halo(r, a):
    """Sharpened too much: bright and dark rims along the edges, and often stronger colours."""
    a = np.clip(a, 0, 255); a = a + r.uniform(.4, 2.2) * (a - cv2.GaussianBlur(a, (0, 0), r.uniform(.7, 3)))
    if r.random() < .3: g = a.mean(2, keepdims=True); a = g + (a - g) * r.uniform(1.03, 1.2)
    return np.clip(a, 0, 255)


def damage(r, a, size):
    """Shrink the picture to size (w, h) the way sharing and re-uploading does: blur, noise, JPEG, GIF colours."""
    w, h = size; W = a.shape[1]
    if r.random() < .5: a = cv2.GaussianBlur(a, (0, 0), r.uniform(.2, .55) * max(W / w, 1))
    if r.random() < .35: a = jpeg(r, u8(a), 45, 95)
    if r.random() < .45:  # saved smaller once more, then enlarged again: it has more pixels than detail
        k = r.uniform(.4, .95); a = cv2.resize(a, (max(int(w * k), 8), max(int(h * k), 8)), interpolation=r.choice(FILTERS))
        if r.random() < .6: a = jpeg(r, u8(a), 45, 95)
    a = cv2.resize(a, (w, h), interpolation=r.choice(FILTERS)).astype(np.float32)
    if r.random() < .25: a = smear(r, a)
    if r.random() < .35: a = halo(r, a)
    if r.random() < .3: a = a + np.random.default_rng(r.getrandbits(32)).normal(0, r.uniform(.5, 7), a.shape[:2] + (r.choice([1, 3]),)).astype(np.float32)
    a = u8(a); k = r.random()
    if k < .16:  # animated stickers have few colours, mixed with a dot pattern
        im = Image.fromarray(a); im = im.convert("P", palette=Image.WEB, dither=Image.FLOYDSTEINBERG) if r.random() < .12 else im.quantize(r.choice([64, 128, 256, 256]), Image.MEDIANCUT, dither=Image.FLOYDSTEINBERG if r.random() < .8 else Image.NONE)
        a = np.asarray(im.convert("RGB"))
        if r.random() < .6: a = jpeg(r, a, 60, 95)
    elif k < .94: a = jpeg(r, a, 28, 95)
    return a


def load(f):
    im = Image.open(f); im = im.convert("RGBA") if im.mode in ("P", "LA", "RGBA") else im.convert("RGB")
    if im.mode == "RGBA": b = Image.new("RGB", im.size, "white"); b.paste(im, mask=im.split()[3]); im = b
    return im


def sample(r, im, patch, scale, long_side, p_mark=.8, p_caption=.35):
    """One training example.

    The picture is brought to a size where its small copy has the given long side; the pair is then cut to `patch` pixels.
    Returns damaged (patch, patch, 3), clean at the small size, clean at `scale` times the size, mark strength at the small size.
    """
    w, h = im.size; k = long_side / max(w, h)
    if min(w, h) * k < patch: k = patch / min(w, h)
    w, h = max(round(w * k), patch), max(round(h * k), patch); up = scale if scale > 1 else min(r.uniform(1, 2.6), max(1100 / max(w, h), 1))
    big = im.resize((round(w * up), round(h * up)), Image.LANCZOS if up * k < 1 else Image.BICUBIC)
    if r.random() < .5: big = big.transpose(Image.FLIP_LEFT_RIGHT)
    if r.random() < p_caption: big = caption(r, big)
    clean = np.asarray(big, np.float32); marked = clean; m = np.zeros(clean.shape[:2], np.float32)
    if r.random() < .3:  # a change of light and colour, so all backgrounds are met
        clean = np.clip(255 * (clean / 255) ** r.uniform(.7, 1.4) * np.array([r.uniform(.9, 1.1) for _ in range(3)], np.float32), 0, 255); marked = clean
    if r.random() < p_mark:
        marked, m = stamp(r, clean)
        if r.random() < .06: marked, m2 = stamp(r, marked); m = np.maximum(m, m2)
    # cut first (with a border), so only the needed part is computed
    ys, xs = np.nonzero(m > .1); x = y = None
    if len(xs) and r.random() < .85: i = r.randrange(len(xs)); x, y = xs[i] / up - r.uniform(.1, .9) * patch, ys[i] / up - r.uniform(.1, .9) * patch
    else: x, y = r.uniform(-.2, 1.2) * (w - patch), r.uniform(-.2, 1.2) * (h - patch)
    x, y = int(min(max(x, 0), w - patch)), int(min(max(y, 0), h - patch))
    X, Y, S = round(x * up), round(y * up), round(patch * up); X, Y = min(X, clean.shape[1] - S), min(Y, clean.shape[0] - S)
    c, d, m = (q[Y:Y + S, X:X + S] for q in (clean, marked, m))
    low = damage(r, d, (patch, patch)); small = cv2.resize(c, (patch, patch), interpolation=cv2.INTER_AREA); strength = cv2.resize(m, (patch, patch), interpolation=cv2.INTER_AREA)
    return low, u8(small), u8(c), strength


if __name__ == "__main__":
    files = json.load(open(sys.argv[1])); r = random.Random(int(sys.argv[3]) if len(sys.argv) > 3 else 0); P = 224; S = Image.new("RGB", (6 * P, 6 * P))
    for i in range(18):
        a, b, _, m = sample(r, load(r.choice(files)), P, 1, r.choice([240, 300, 400]), 1)
        S.paste(Image.fromarray(a), (i % 3 * 2 * P, i // 3 * P)); b = b.copy(); b[m > .04] = b[m > .04] // 2 + np.array([127, 0, 0], np.uint8); S.paste(Image.fromarray(b), ((i % 3 * 2 + 1) * P, i // 3 * P))
    S.save(sys.argv[2], quality=95)

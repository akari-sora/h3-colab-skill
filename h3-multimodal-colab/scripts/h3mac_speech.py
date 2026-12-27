"""Which words of a prompt are spoken. H3 burns a spoken line in as a subtitle, now and then with wrong characters, and nothing in the
prompt prevents it; so the sound is made from the whole prompt and the picture from the prompt without those words.

``<d>[Language] ...</d>`` is always speech, and a prompt that uses it writes its signs in quotes: then no quote is touched. Without it a
quote is speech, writing (a sign, a title, a name) or unclear. Only sure speech is left out, that is a person, a verb of speech and the words
right behind it: a sign that lost its text is worse than a subtitle. Whoever asks learns when a quote was unclear."""
import re

LINE = r"<d>.*?</d>"
QUOTE = r'(?<!\d)"[^"\n]+"|“[^”\n]+”|「[^」\n]+」|『[^』\n]+』'
PAUSE = r"(?<![ \t])[ \t]*(?:[,:，：][ \t]*)?"  # the comma or colon before the words goes with them
STOP = re.compile(r'(?<!\bDr)(?<!\bMr)(?<!\bMs)(?<!\bMrs)[.!?](?=\s)|[;。！？；\n"”」』]|</d>')  # the end of what belongs to a quote
ENDS = re.compile(r"[.,!?。，！？…]$")  # inside its quotes, as speech ends and a sign does not

NAME = r"(?-i:[A-Z])\w+"
SAYS = (r"(?:says?|said|saying|speaks?|speaking|asks?|asking|repl(?:y|ies|ying)|answers?|answering|responds?|whispers?|whispering|shouts?|shouting"
        r"|yells?|yelling|screams?|screaming|cr(?:y|ies|ying)|calls? out|calling out|murmurs?|murmuring|mutters?|muttering|exclaims?|announces?"
        r"|announcing|declares?|explains?|warns?|tells?|telling|continues?|continuing|adds?|adding|sings?|singing|narrates?|narrating"
        r"|reads? (?:aloud|out)|reading (?:aloud|out))")
PERSON = (r"(?:\b(?:voice|narrator|host|hostess|man|men|woman|women|boys?|girls?|child|children|kids?|persons?|people|friends?|speaker|teacher|student"
          r"|captain|clerk|waiter|waitress|barista|chef|nurse|doctor|officer|soldier|driver|father|mother|dad|mom|robot)\b(?!['’])|\(S\d+\)|<Subject \d+>)")
WHO = rf"(?:\b(?:he|she|they|i|we|who)\b(?!['’])|{PERSON})"
SIGN = (r"(?:signs?|\w*boards?|labels?|titles?|headlines?|captions?|subtitles?|text|words?|letters?|notes?|characters|logos?"
        r"|posters?|screens?|displays?|banners?|cards?|menus?|pages?|shirts?|stickers?|newspapers?|plaques?|doors?|mugs?|caps?|clocks?)")
THING = (rf"(?:{SIGN}|neon|graffiti|hats?|hoodies?|jerseys?|tattoos?|cakes?|phones?|plates?|books?|covers?|box(?:es)?|bottles?|jars?|bags?|tags?"
         r"|packag(?:es?|ing)|messages?|flags?|papers?|walls?|windows?|balloons?|badges?|tickets?|marquees?|tombstones?|placards?|receipts?|websites?|apps?|tv"
         r"|sweaters?)")
# What may stand between the verb and the words: "softly", "the line of @audio1", "in Mandarin Chinese", "in a low, tired voice", "to Dr. Wu", "to the camera".
HOW = (r"(?:,?\s+(?:\w+ly|again|back|aloud|out|first|in {NAME}(?: {NAME})?|in the voice of \S+|(?:the|his|her|their) lines?(?: of \S+)?|and|but|(?:in|with) (?:an?|his|her|their) (?:[\w-]+,? ){0,5}?(?:voice|tone|whisper"
       r"|accent|smile|wink|laugh|grin|nod)|(?:to )?(?:him|her|them|us|me|himself|herself|the (?:camera|viewers?|audience)|(?:the|an?|his|her|their) (?:\w+ )?" + WHO +
       r"|<Subject \d+>|(?:(?:Dr|Mr|Ms|Mrs)\. )?{NAME})),?)*").replace("{NAME}", NAME)
FAR = r"(?:(?!\b(?:and|as|while|then|when|where)\b)[^,:])*"  # nothing else happens before the colon
SPOKEN_EN = re.compile(rf"\b{SAYS}\b{HOW}\s*[,:]?\s*$|\b{SAYS}\b(?P<far>{FAR}(?:,{FAR})?):\s*$", re.I)
SUBJECT = re.compile(rf"{WHO}\W*(?:\w+ly\W+)?(?:(?:is|are|then|and|also)\s+)?$", re.I)  # right before the verb
AT = r"(?:behind|beside|above|below|over|under|near|around|before|on|in|of|from|to|by|for|with|next to|in front of|across from|opposite)"
OTHER = re.compile(rf"\b{AT}\s+(?:(?:the|an?|his|her|their|two|one)\s+)?(?:[\w-]+\s+)?{WHO}\W*(?:\w+ly\W+)?$|"   # "the poster behind the man" says
                   r"\b(?:the|an?|his|her|their)\s+(?:[\w-]+\s+){1,3}?(?:he|she|they|i|we)\b[^,]*$", re.I)              # "the sign he holds" says
FIRST = rf"\W*(?:then\s+|suddenly\s+)?(?:(?:the|an?|one|two|his|her|their)\s+)?(?:(?!(?:{AT}|the|an?|his|her|their)\b)[\w-]+\s+){{0,3}}?"
STARTS = re.compile(rf"\W*(?:then\s+|suddenly\s+)?(?:he|she|they|i|we)\b(?!['’])|{FIRST}{PERSON}", re.I)   # "The woman in the blue coat smiles and"
THING_STARTS = re.compile(rf"{FIRST}{THING}\b", re.I)                                                     # "The cake on the table"
ANYBODY = re.compile(rf"{WHO}|\b(?:his|her|their)\b", re.I)
NOT_WHO = re.compile(rf"\b(?:that|which|it)\s+(?:\w+ly\s+)?$|^\W*(?:the|an?|his|her|their)\s+{PERSON}\s+(?!\w+ly\b)[\w-]+\s+$", re.I)  # "a truck that" says, "the chef apron" says
WRITES_TOO = re.compile(r"\b(?:(?:add|sing|announc|answer|declar|call|explain|narrat|tell)(?:s|es|ing)?(?: out)?"
                        r"|read(?:s|ing) (?:aloud|out))\s*$", re.I)  # she adds "SALE" to the board
GOES_ON = re.compile(r"(?:,|\band)\s*(?:then\s+|\w+ly\s+)*$", re.I)  # "... looks up and" says
CALLED = re.compile(rf"\b(?:dialogue|voice-?over|narration|(?:his|her|their|spoken) lines?)(?: \([^()]*\)| in {NAME})?:\s*$|"
                    r"(?:台[詞词]|[對对]白|旁白|[畫画]外音)(?:[（(][^（）()]*[)）])?[：:]\s*$", re.I)
WRITTEN_EN = re.compile(rf"\b(?:{THING}(?: that| which)? (?:says?|saying|reads?|shows?|spells?)|(?:read|label|labell|print|mark|engrav|embroider|spell"
                        r"|show|display)(?:ed|ing)|titled|written|called|named)(?:\s+[\w'-]+){0,3}[,:]?\s*$|\breads?[,:]?\s*$", re.I)
NEAR_SIGN = re.compile(rf"\b{SIGN}(?:\s+[\w'-]+){{0,3}}[,:]?\s*$", re.I)
NOUN_NEXT = re.compile(r"\s+(?!(?:and|then|while|as|with|before|after|when|but|in|to|into|at|\w+ly|he|she|they|who|which)\b)[a-z]")  # a "GLOW" bottle
SAID_AFTER = re.compile(rf"\s*(?:(?!and\b|as\b|while\b)[a-z][\w'-]*\s+){{0,3}}{WHO}\s+(?:\w+ly\s+)?{SAYS}\b|\s*{SAYS}\s+(?:the|an?|his|her)\s+(?:\w+\s+)?{PERSON}", re.I)
SAID_AFTER_COMMA = re.compile(rf"\s*(?:[\w'<>()-]+\s+){{1,4}}?{SAYS}\b", re.I)

SAYS_ZH = (r"(?:(?<![小傳传聽听據据解圖图學学])[說说]|(?<![顧顾疑學学訪访快])[問问]|[喊吼唸]|(?<!快)答|(?<![紀纪概懷怀想理信觀观留])念|(?:大|尖|喊|呼)叫|叫(?=道)"
           r"|(?<=[聲声笑])道|低[語语]|耳[語语]|回[應应]|解[釋释]|宣布|唱(?=[道著着]?\s*[：:，,]))")
SPOKEN_ZH = re.compile(SAYS_ZH + r"[道著着了出]?\s*(?P<pause>[：:，,])?\s*$")
WHO_ZH = re.compile(r"[他她我你妳您們们人者員员師师長长闆娘媽妈爸姐妹哥弟爺爷奶叔姨伯婆孩童兒儿友]|[主配]角|老板|主播|主持|旁白|女士|先生|小姐|男子|女子|學生|学生")
THING_ZH = re.compile(r"[牌幕報报紙纸信碑圖图框袋瓶盒罐杯帽恤頁页裝装籤签貼贴螢荧]|(?<!老)[板]|[條条](?!件)|[標标][題题語语]|[燈灯]箱|[書书](?!包)|手[機机]|[電电][視视腦脑]|[廣广](?:告|播)|[簡简][訊讯]|[訊讯]息|短信"
                      r"|漫[畫画]|霓虹|[門门]上|[牆墙]上")
# "the sign he holds" says, "on it" says; not "in a low voice" says or "smiling" says
OF_ZH = re.compile(r"的([^的，,。]{2,8})[說说]|()(?:(?<![台街路床車车船地])上[面頭头]?|[裡里內内背正封]面|背[後后]|[車车杯瓶]身|杯底|[價价]目表)[說说]")
HOW_ZH = re.compile(r"[聲声]|[語语][氣气調调]|口[吻氣气]|[著着]$")
WRITTEN_ZH = re.compile(r"(?:[寫写印刻][著着有了道成]?|字[樣样]|招牌|看板|告示牌?|[標标][題题語语]|[書书]名|字幕|[牌板幕報报條条語语紙纸信碑]上面?|(?:名|[他她我它])叫"
                        r"|叫做|名[為为]|[稱称][為为])[說说]?[^，,。說说問问喊]{0,6}[：:，,]?\s*$")
WRITTEN_SAYS_ZH = re.compile(r"(?:上面?|字幕)[說说][^，,。]{0,2}$|[寫写印刻][^，,。]{0,3}$")
AT_ZH = re.compile(r"(?:[指看望對对拿舉举朝][著着向起]|[對对](?![白面話话]))[^，,。的]{0,8}$")  # she points at the sign and says
NAME_NEXT_ZH = re.compile(r"\s*(?:的(?!時候|时候|同時|同时)|[這这那]|[一二兩两三四五六七八九十][個个]字)")
SAID_AFTER_ZH = re.compile(r"\s*[，,]?[^，,。「」『』！？\n]{0,8}(?:[說说問问喊答吼]|大叫|叫道)[道著着]?\s*[。，,：:！!\n]")
# Somebody speaks in this sentence, so a quote in it is not surely writing.
TALK = re.compile(rf"\b(?:{SAYS}|talk\w*|chat\w*|dialogue|convers\w+|voice\w*|narrat\w+|lines?|speech)\b|[說说問问喊吼唸念答唱講讲談谈聊叫]|[對对]白|台[詞词]|旁白", re.I)

SUBTITLES = re.compile(r"\b(?:sub-?titl(?:es?|ed)|captions?|captioned)\b(?![- ]?(?:free|off))|字幕", re.I)
NO = re.compile(r"\b(?:no|not|non|without|never|zero|free of|avoid|omit|exclude|nor|negative|remove|hide)\b|n['’]t\b|不(?![停斷断時时同久過过僅仅])|(?<!特)[別别]|[沒没無无勿]|免(?![費费])"
                r"|去除|禁止", re.I)
NONE_BEHIND = re.compile(r"\s*[:：]\s*(?:none|no|off|false|[無无沒没])|\s+(?:(?:is|are|should|must|may|will|do|does)(?:\s+not|n['’]t|\s+never)|not|off)\b|\s*[也都]?[不沒没無无]", re.I)
# "Do not show any logos or English subtitles": the no is for everything that follows, unless an item takes it back ("but with ...").
FORBIDS = re.compile(r"\W*(?:please\s+)?(?:do not|don['’]t|avoid|exclude|omit|remove|hide|negative\b|without|no\b(?=.*\bor\b))|\W*(?:去除|移除|禁止|避免|請?勿|请勿)", re.I)
SHOWN = re.compile(r"\bat the (?:bottom|top)\b|\b(?:appears?|shows?|below)\b|[下上]方|底部|[顯显]示", re.I)
TAKEN_BACK = re.compile(r"\b(?:but|with|add)\b|[但要加配有]", re.I)
# "No music, white subtitles at the bottom": how they look or where they stand is only said of subtitles that are wanted.
LOOKS = re.compile(r"\b(?:english|chinese|mandarin|japanese|korean|spanish|french|german|bilingual|white|yellow|black|bold|large|bottom|top|below|lower|cent(?:er|re)"
                   r"|appears?|shows?|reads?|with|add|each)\b|[中英日韓韩]文|[雙双][語语]|[白黃黄黑]色|[下上]方|底部|[顯显]示|出[現现]|[有要加配]", re.I)
CUT = "\0"


def is_said(before, quote, after):
    """True: the words in this quote are spoken; False: they are written somewhere, or a name; None: unclear."""
    start = max((m.end() for m in STOP.finditer(before)), default=0)
    clause, inside = before[start:], quote[1:-1].strip()
    ends = bool(ENDS.search(inside))
    zh = SPOKEN_ZH.search(clause)
    if zh:
        at, part = AT_ZH.search(clause), re.split(r"[，,](?=.*\w)", clause)[-1]
        if WRITTEN_ZH.search(clause) and not at:
            return False if WRITTEN_SAYS_ZH.search(clause) else None
        of = OF_ZH.search(part)
        if NAME_NEXT_ZH.match(after) or THING_ZH.search(part) and not at or of and not (of[1] and (WHO_ZH.search(of[1]) or HOW_ZH.search(of[1]))):
            return None
        return True if WHO_ZH.search(clause) or zh["pause"] and ends else None
    if WRITTEN_ZH.search(clause):
        return False
    if CALLED.search(clause):
        return None if THING_ZH.search(re.split("[，,]", clause)[-1]) else True
    en, written = SPOKEN_EN.search(clause), WRITTEN_EN.search(clause)
    if en and not (written and written.start() >= en.start()):
        subject, pause = clause[:en.start()], re.search(r"[,:]\s*$", clause)
        if re.search(rf"\b{SIGN}(?: that| which)? *$", subject, re.I) and not pause:
            return False
        if NOUN_NEXT.match(after) or en["far"] is not None and (not ends or re.search(rf"\b{THING}\b", en["far"], re.I)):
            return None
        if WRITES_TOO.search(clause) and (not ends or re.match(r"\s+(?:to|on|onto|in|into)\b", after)) or NOT_WHO.search(subject):
            return None
        person, last = STARTS.match(subject), re.split(r",|\b(?:and|while|as|when)\b", subject)[-1]
        if SUBJECT.search(subject):
            return True if STARTS.match(last) or not OTHER.search(last) else None
        named = re.fullmatch(r"\W*[A-Z][\w-]+\s+(?:\w+ly\s+)?", subject)
        thing = THING_STARTS.match(subject) or re.search(rf"\b{THING}\b", re.split(r",|\band\b", subject)[-1], re.I)
        return True if ends and not thing and (named or person or GOES_ON.search(subject) and ANYBODY.search(subject)) else None
    if written:
        return None if re.search(r"(?:reads?|called)[,:]\s*$", clause, re.I) and not re.search(rf"\b{SIGN}\b", clause, re.I) else False
    if ends and not clause.strip() and (SAID_AFTER_ZH.match(after) or SAID_AFTER.match(after) and not re.match(r"\s*(?!(?:He|She|They|I|We)\b)[A-Z]", after)):
        return True
    if inside.endswith(",") and SAID_AFTER_COMMA.match(after):
        return True
    if NEAR_SIGN.search(clause) and not ends:
        return False
    alone = ends or not re.search(r"\w", clause) or re.search(r"[:：]\s*$", clause)
    return None if alone or TALK.search(clause + STOP.split(after)[0]) else False


def without_speech(prompt):
    """(the prompt without the words that are spoken in it, or None when none are or nothing else is left; whether every quote was clear)"""
    lines = re.search(LINE, prompt, re.S)
    sure = True

    def cut(m):
        nonlocal sure
        if lines:
            return CUT
        begin = m.start("words")
        said = is_said(prompt[max(0, m.start() - 300):begin], m["words"], prompt[m.end():m.end() + 80])
        sure = sure and said is not None
        return CUT if said else m.group(0)

    left = re.sub(rf"{PAUSE}(?P<words>{LINE if lines else QUOTE})", cut, prompt, flags=re.S)
    if CUT not in left:
        return None, sure

    def close(m):
        """What stands where words were: the sentence ends there unless it goes on."""
        last, gap, after = left[:m.start()].rstrip(CUT + " \t")[-1:], m["gap"], left[m.end():m.end() + 1]
        if last in ("", "\n") or last in ".!?。！？]" or after and after in ".,;:!?，。；：、！？)]）】/—–-":
            return "" if after in ("", "\n") or after in ".,;:!?，。；：、！？)]）】/" or last in ("", "\n") else gap
        if after.isascii() and after.islower() or last > "\u3000" and after and after in "時时的就便後后並并也而":
            return gap or ("" if last > "\u3000" else " ")
        return ("。" if last > "\u3000" else ".") + (gap or ("" if after in ("", "\n") or last > "\u3000" else " ") if after not in ("", "\n") else "")

    left = re.sub(rf"{CUT}(?:[ \t/]*{CUT})*(?P<gap>[ \t]*)", close, left)
    return (left if re.search(r"\w", left) else None), sure


def subtitles_wanted(prompt):
    """Whether the prompt asks for subtitles: the picture then needs the words. Most prompts that name them say "no subtitles"."""
    text = re.sub(LINE, " ", prompt, flags=re.S)

    def wanted(m):
        sentence = re.split(r"[.!?;。！？；\n]", text[:m.start()])[-1]
        parts = re.split(r"[,，、]|\bbut\b|但", sentence, flags=re.I)
        rest = re.split(r"[.!?;。！？；\n,，、]", text[m.end():])[0]
        if NO.search(parts[-1]) or NONE_BEHIND.match(text, m.end()):
            return False
        whole = sentence + re.split(r"[.!?;。！？；\n]", text[m.end():])[0]
        shown = SHOWN.search(parts[-1] + " " + rest) and not re.search(r"\bn?or\b", parts[-1] + whole[len(sentence):], re.I)
        if FORBIDS.match(whole) and not shown and not TAKEN_BACK.search(parts[-1]) and not re.search(r"\bbut\b|但", sentence, re.I):
            return False
        return not any(map(NO.search, parts[:-1])) or bool(LOOKS.search(parts[-1] + " " + rest))
    return any(map(wanted, SUBTITLES.finditer(text)))

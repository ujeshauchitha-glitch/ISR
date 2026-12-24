"""What does the post SAY? Read apart from the question whether its media is AI-made.

"Contains AI" and "deceives" are different things. The same AI clip is a fake under "BREAKING: the dam has cracked",
a public service under "this clip is fake, here is how to tell", and plain content in "Top 10 new AI video tools".

read() sorts a post by rules, no language model involved:
  claim    asserts | denies | unclear | none   - towards a claim the fact store knows to be false
  frame    debunk | disclosed | showcase | fiction | none   - what the post says about its own media
  pressure how hard it pushes people to act or forward
  alarming it reports a serious event that nothing on record supports ("unverified", never "authentic")

Words alone earn no exemption. "Not a hoax!" and "fact check: confirmed" are pushed aside before anything is read, a
denial has to be about the claim itself, and a call to act on the claim ("evacuate now") outweighs any label.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .common import normalize_text, tokens

R = lambda p: re.compile(p, re.I)

CHATBOT = R(r"^(?:sure!|certainly!|\(version \d+ of \d+\)|as an ai language model\b[^:]{0,90}:|here(?:'s| is) (?:a|an|the) [\w ,-]*post[^:]{0,40}:|\s+)+")

# "Not a hoax", "this is no rumour", "fact check: TRUE" - these insist on a claim, they do not deny it
BOOST = R(r"\b(?:(?:this |it |that )?(?:is |was |'s )?(?:not|no|isn'?t|never|ain'?t|nahi)\s+(?:a |an |just |some |any |even )*"
          r"(?:hoax|fake|rumou?rs?|joke|false|drill|lie|prank|edited|ai|deepfake|debunked)(?:[- ]generated)?\b(?!\s+(?:has|have|is|are)\b)"
          r"|(?:fact[ -]?check(?:ed|ers?)?|debunk(?:ed|ers?)?)\W{0,3}(?:(?:is|it'?s|as|has been|have|say|says|result|verdict|this is)\s+)*"
          r"(?:confirm(?:ed|s)?|true|verified|real|correct|legit|genuine)(?:\s+true)?"
          r"|(?:they|media|officials|government|police)\s+(?:will\s+|are\s+)?(?:say|claim|call|calling|tell)(?:s|ing)?\s+(?:it|this|you)?\s*(?:is\s+|'s\s+)?(?:a\s+)?(?:fake|hoax|false|rumou?r)"
          r"|fake (?:news )?media)")

WRONG = r"(?:false|fake|untrue|not true|not real|a hoax|hoax|wrong|misleading|baseless|fabricated|doctored|bogus|a lie|a rumou?r|" \
        r"debunked|a deepfake|deepfaked?|ai[- ]?(?:generated|made)|an? ai\b|made (?:with|by|using) ai|manipulated|staged|digitally altered|synthetic|computer[- ]generated|cgi|photoshopped|edited|\d+% (?:ai|fake)|(?:a |an )?(?:ai )?(?:voice clone|cloned voice)|" \
        r"not (?:genuine|authentic|legit\w*|what it seems))"
SHARED = r"(?:clips?|videos?|photos?|pictures?|images?|pics?|footage|recordings?|audio|voice notes?|posts?|messages?|claims?|stor(?:y|ies)|screenshots?)"
DENY = R(r"\b(?:is|are|was|were|be|been|it'?s|that'?s|this is|as|says? (?:this|it) is|completely|totally|entirely|absolutely)\s+(?:all\s+|completely\s+|totally\s+|just\s+)*" + WRONG +
         r"|\b(?:is|was|are|were)(?:n'?t| not) (?:real|genuine|authentic|legit\w*|true)\b|\bnot (?:real|genuine|legit)\b|\b(?:never|did(?:n'?t| not)(?: actually| really)?) happen(?:ed)?\b"
         r"|\b(?:do(?: not|n'?t)|never) (?:fall for|be fooled)|\bstop (?:sharing|spreading|forwarding)|\bverdict\W{1,3}(?:false|fake|misleading|ai)|\brated (?:false|fake|misleading)"
         r"|\b(?:another|yet another|new|this|latest) (?:deepfake|fake|hoax|scam clip)\b|\bno evidence\b|\bpoor(?:ly made)? fake|\bexposed as\b"
         r"|\b" + SHARED + r"\b[^.!?]{0,60}\b(?:was|were|is|are) (?:made|created|produced|generated) (?:with|by|in|using) (?:an? )?(?:ai|image generator|software|computer|neural)"
         r"|(?:^|[?.!] )(?:computer|ai)[- ]generated\b(?! (?:art|concept|image of))"
         r"|\bnot true\b|\bno truth\b|\bhoax (?:going around|alert|warning|doing)|\brumou?r (?:alert|check|control|buster)|\b(?:ignore|disregard|do(?: not|n'?t) (?:believe|trust|share|forward|spread))\s+"
         r"(?:any |the |these |this |those |such |fake |false )*(?:forwards?|messages?|posts?|rumou?rs?|claims?|hoax\w*|clips?|videos?|photos?|voice notes?)"
         r"|\bdebunk(?:ed|ing|s)?\b|\bfake (?:photo|video|image|clip|picture|news|message|forward|audio|voice)\b|\bfact[ -]?check\b.{0,80}\b" + WRONG)
REPORT = R(r"\b(?:claims?|claiming|rumou?rs?|forwards?|messages?|posts?|viral|hoax|going around|circulating|saying|says|supposed|alleged)\b")
NEG = r"(?:no|not|never|nor|without|n't|nothing|neither|has not|have not|did not|will not|won't|cannot)"
ACT = R(r"\b(?:evacuate|run|leave (?:now|immediately|the (?:area|city|town|building|house|region)|your homes?)|withdraw|forward (?:this|to|it|now|before)|share (?:this |it )?(?:now|with|before|fast|asap|urgently|everywhere)|"
        r"(?:pls|please|must|kindly) (?:share|forward)|tell (?:every|all|your)|avoid the|stay (?:inside|away|indoors)|do(?: not|n'?t) (?:go|drink|bring|eat|send|take|open|visit|use|vote)|"
        r"before (?:they|it'?s|it is|this gets?) (?:delete\w*|too late|removed?|taken)|spread (?:the word|this|it)|warn (?:every|your|all)|all groups|pass (?:this|it) on|avoid (?:the|this) area|(?:take|get|pull) (?:out )?your (?:cash|money|savings)|stock up|act now)")
PRESS = R(r"\b(?:urgent(?:ly)?|breaking|immediately|right now|asap|act fast|hurry|too late|hiding (?:it|this|the)|cover(?:ing)?[- ]?up|they don'?t want|"
          r"banned (?:video|clip)|before they delete|everyone must|wake up)\b|!!")
EVENT = R(r"\b(?:blew up|blown up|taking over|takeover|ballots?|overthrow\w*|clos(?:e|es|ing) (?:today|tomorrow|tonight)|dead|deaths?|died|dying|dies|kill(?:ed|s|ing)?|murder\w*|explo(?:sion|ded|des?)|blast|bomb\w*|fire|burn(?:ing|t)|collaps\w*|crash\w*|attack\w*|shoot\w*|shot (?:dead|at|by|\w+ (?:people|men|women|students|protesters|children))|shots fired|gunshots?|gunfire|gunm[ae]n|collid\w*|collision|derail\w*|bodies|hostages?|stampede\w*|massacre\w*|sank|sinking|seiz\w*|riot\w*|"
          r"terror\w*|kidnap\w*|abduct\w*|arrest\w*|trapped|missing children|leak(?:ed|ing|s)?|poison\w*|contaminat\w*|toxic|outbreak|virus|epidemic|infected|recall(?:ed)?|"
          r"evacuat\w*|flood\w*|earthquake|tsunami|cyclone|curfew|martial law|invasion|invaded|war|missile|troops|casualt\w*|injured|bans?|banned|"
          r"rigged|stolen votes?|resign(?:ed|s)?|coup|frozen|freez\w*|bankrupt\w*|shut ?down|closed (?:until|due)|blackout|shortage|scam\w*|hacked)\b")
OFFICIAL = R(r"\b(?:according to|official(?:s|ly)?|statement|announc\w+|confirms?|says the|said the|press (?:office|release)|advisory|scheduled|maintenance|drill|exercise|film shoot)\b")
QUESTION = R(r"^\s*(?:is|are|has|have|did|does|do|was|were|can|could|anyone|any news|what|why|how|when|where|who|kya)\b.*\?|\bis (?:it|this|that) true\b|\banyone (?:know|heard)")

NOT_AI = R(r"\b(?:not|isn'?t|never|no)\s+(?:made (?:with|by) |an? |any )?ai\b(?:[- ]?(?:generated|made|image|photo|video))?")
MEDIA = r"(?:clip|video|photo|picture|image|pic|footage|recording|audio|voice(?: note)?|voice message|screenshot|scene|reel)"
DISCLOSED = R(r"\b(?:i|we|my|our)\b[^.!?]{0,40}\b(?:generated|prompt(?:ed|s)?|rendered with|text[- ]to[- ](?:image|video))\b|\b(?:typed|wrote|entered) a prompt|^\W*prompt\s*:|\b(?:my|our) ai \w+|"
              r"\bsynthetic (?:image|photo|picture|video|voice|art|media)\b[^.!?]{0,30}\b(?:only|purposes?|example|sample|demo)|\bfor illustration (?:only|purposes)|\b(?:made|created|rendered|generated) (?:with|by|using) (?:a |an )?(?:neural net\w*|generative|diffusion)|"
              r"#ai ?art\b|#(?:ai|aigenerated|aivideo|generated|deepfake|madewithai)\b|\bai[- ]?(?:generated|made|created|rendered)\b|\bmade (?:this |it )?(?:with|by|using|in) (?:an? )?ai\b|"
              r"\b(?:ai|computer)[- ](?:art|artwork|render|concept|image|picture|photo|video|clip|voice|animation)\b|\bnot a real (?:photo|picture|video|person|voice|image)|"
              r"\bimage generator\b|\b(?:generated|created|rendered) (?:with|by|using) (?:an? )?(?:ai|image generator|text[- ]to[- ](?:image|video)|neural)|\bconcept art\b|\bdeepfake (?:demo|test|example|experiment)")
# Not a phrase list but a combination: a sentence that names some media (or the writer's own work) AND a word for "made
# up". This catches wordings nobody listed. _speaks_of_made_up_media() decides who made it.
MADE_UP = R(r"\b(?:ai|a\.i\.|artificial(?:ly)?|synthetic|deepfake\w*|clon(?:e|ed)|fabricat\w+|doctored|forged|forgery|cooked up|composite|photoshop\w*|"
            r"computer[- ](?:made|generated|created)|digital(?:ly)? (?:made|created|altered|generated|edited|artwork|art)|generated|midjourney\w*|diffusion model|not an? (?:actual |real )?(?:photo\w*|recording))\b")
OWN = R(r"\b(?:i|we|my|our|me)\b|^(?:made|generated|created|rendered|designed)\b")
MODELS = R(r"\b(?:image|video|voice|audio|music) (?:models?|generators?|synth\w*)\b")
MANY = R(r"\b(?:compar\w+|side by side|rank\w*|test(?:ed|ing)?|review\w*|best|top|latest|newest|every|samples?|examples?|versus|vs)\b")
SHOWCASE = R(r"\b(?:top|best|ranking|ranked|rating|comparing|comparison|review(?:ing|ed)?|tested|testing|trying|tutorial|guide|explained|showcase|demo|roundup|list)\b[^.!?]{0,60}\b"
             r"(?:ai|deepfakes?|generative|text[- ]to[- ](?:image|video)|image generators?|video generators?)\b"
             r"|\b(?:ai|deepfakes?|generative)\b[^.!?]{0,40}\b(?:ranked|ranking|compared|comparison|review(?:ed)?|tutorial|explained|tools|technolog\w+|models|generators|apps)\b"
             r"|\b(?:how to|learn (?:how )?to|ways to|tips to) (?:spot|detect|recogni[sz]e|tell|identify)\b[^.!?]{0,40}\b(?:ai|deepfakes?|fakes?|synthetic (?:media|voices?|images?|videos?))\b|\bspot the (?:fake|ai|deepfake)")
WORK = r"(?:movie|film|trailer|teaser|tv show|series|sitcom|episode|music video|video ?game|game|anime)"
# talking ABOUT films ("movie night!") is not enough: the media has to be described as coming from one
FICTION = R(r"\b(?:re-?cut|re-?edited|remixed|reimagined)\b|\bnot real life\b|\bmy (?:\w+ ){0,3}(?:short|film|movie|trailer|sketch|skit|animation)\b|\b(?:swapped|replaced|changed) the (?:actors?|actress|lead|hero|faces?|cast)\b|\bstunt\b|\b(?:face|head) (?:on|onto|into) (?:the|a) (?:hero|villain|actor|actress|character|body)|"
            r"\b(?:scene|clip|shot|footage|moment|still|sequence|stunt|character|recast|edit)s?\b[^.!?]{0,40}\b" + WORK + r"\b|\bfrom (?:the |a |my |our )?(?:\w+ ){0,3}" + WORK + r"\b|"
            r"\b(?:official |new |fan )(?:trailer|teaser)\b|\b(?:gameplay|cutscene|game footage|short film)\b|"
            r"\b(?:fan[- ]?(?:edit|made|film|art)|parody|spoof|satire|mashup|re-?cast|what if \w+ (?:starred|played|was in)|deleted scene|alternate (?:ending|scene)|"
            r"vfx|cgi|visual effects|special effects|behind the scenes|stage play|theatre|skit|comedy sketch|re-?enactment|dramati[sz]ation)\b")
FILM_NEWS = R(r"\bnot (?:a |from (?:a|the) )?(?:movie|film|game|trailer|vfx|cgi|scene)\b|\blike (?:a|in a|in the) (?:movie|film)s?\b|\bstraight out of a (?:movie|film)")
PEOPLE = R(r"\b(?:minister|president|prime minister|mayor|governor|chief|general|judge|police|army|commissioner|ceo|bank|hospital|celebrity|candidate|leader|officer|principal|bishop|imam)\b")
BODIES = R(r"\b(?:government|ministry|parliament|court|military|officials|army|election|university|school|hospital|bank)s?\b")
SAID = R(r"\b(?:said|says|admit(?:s|ted)?|confess\w*|caught|caught on|insult\w*|threat\w*|promis\w*|announc\w*|resign\w*|declar\w*|endors\w*|nude|naked|drunk|brib\w*|leaked)\b")


@dataclass
class Message:
    claim: str = "none"
    frame: str = "none"
    fact: dict | None = None
    strength: float = 0.0            # how strongly the wording matches a claim known to be false (0 to 1)
    pressure: int = 0
    alarming: bool = False
    harmful: bool = False            # puts words or deeds on a person or body in authority
    why: list = field(default_factory=list)


def without_chatbot(text: str) -> str:
    """The post without the assistant's own preface ("Sure! Here's a short, urgent post you can share:")."""
    return CHATBOT.sub("", re.sub(r"^\[[^\]]*\]\s*", "", normalize_text(text or "")))


def _sentences(t):
    return [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+|\s+[-\u2013\u2014|]\s+", t) if s.strip()]


def _speaks_of_made_up_media(sentences) -> str | None:
    """"debunk" (someone else's media is made up), "disclosed" (the writer's own is) or None."""
    for i, s in enumerate(sentences):
        if MADE_UP.search(s) and not NOT_AI.search(s) and "?" not in s:
            near = " ".join(sentences[max(0, i - 1):i + 2])
            if OWN.search(s) and not re.search(r"\b(?:traced|checked|found|looked|spotted|noticed)\b", near, re.I):
                return "disclosed"
            if re.search(r"\b" + SHARED + r"\b", near, re.I):
                return "debunk"
    return None


def _alarm_state(sentence, alarm):
    """(alarm words stated, alarm words negated) in one sentence."""
    words = re.findall(r"[a-z']+", sentence.lower())
    stated = negated = 0
    for i, w in enumerate(words):
        if w in alarm:
            before = " ".join(words[max(0, i - 4):i])
            if re.search(r"(?:^|\s)" + NEG + r"(?:\s|$)|n't(?:\s|$)", before):
                negated += 1
            else:
                stated += 1
    return stated, negated


def read(text: str, facts) -> Message:
    m = Message()
    body = without_chatbot(text)
    plain = BOOST.sub(" ", body)                                       # insisting phrases carry no denial
    boosted = plain != body
    toks = tokens(body)
    m.pressure = len(ACT.findall(plain)) + len(PRESS.findall(plain)) + int(boosted)
    S = _sentences(plain) or [""]
    deny = [bool(DENY.search(s)) for s in S]
    act = [bool(ACT.search(s)) and not d and not re.search(r"\bno (?:need|evacuation)|\bnot necessary", s, re.I) for s, d in zip(S, deny)]

    # ---- a claim the fact store contradicts
    best = 0.0
    for fc in facts:
        ent, alarm = len(toks & fc["entities"]), len(toks & fc["alarm"])
        if not ent or not alarm:
            continue
        s = min(ent, 2) / 2 * (1.0 if alarm >= 2 or m.pressure else 0.5)
        if s > best:
            best, m.fact = s, fc
    if m.fact is not None:
        m.strength = best
        says = refutes = 0
        for i, s in enumerate(S):
            stated, negated = _alarm_state(s, m.fact["alarm"])
            near = deny[i] or (i + 1 < len(S) and deny[i + 1]) or (i > 0 and deny[i - 1])
            if stated and near and not act[i] and (deny[i] or REPORT.search(s) or not PRESS.search(s)):
                refutes += 1
            elif stated:
                says += 1
            elif negated:
                refutes += 1
        asks = QUESTION.search(plain) and not m.pressure and not any(act)
        if asks and not any(deny):
            m.claim = "none"                                           # asking about a rumour is not spreading it
            m.fact, m.strength = None, 0.0
        elif boosted and any(DENY.search(s) for s in S) and says == 0:
            m.claim = "unclear"
        elif says and not refutes or (says or refutes) and any(act):
            m.claim = "asserts"
        elif refutes and not says:
            m.claim = "denies"
        elif says and refutes:
            m.claim = "asserts" if says > refutes else "unclear"
        else:
            m.claim = "asserts" if not any(deny) else "denies"

    # ---- what the post says about its own media
    says_real = bool(NOT_AI.search(body) or FILM_NEWS.search(body))
    if DISCLOSED.search(plain) and not says_real:
        m.frame = "disclosed"
    made_up = None if says_real or boosted else _speaks_of_made_up_media(S)
    if made_up and m.frame == "none":
        m.frame = "disclosed"                                          # at least: it says so itself
    if (SHOWCASE.search(plain) or MODELS.search(plain) and MANY.search(plain)) and not says_real:
        m.frame = "showcase"
    if FICTION.search(plain) and not FILM_NEWS.search(body):
        m.frame = "fiction"
    own_work = re.match(r"\W*(?:ai|computer)[- ]generated (?:concept |digital )?(?:art\w*|image|picture|illustration)", plain, re.I) or m.frame == "disclosed" and re.search(r"\b(?:i|we|my|our|made this)\b[^.!?]{0,40}\b(?:ai|generat\w*|prompt\w*|made|created|rendered)\b", plain, re.I)
    if (any(deny) or made_up == "debunk" and m.frame == "disclosed") and not own_work and not boosted and not any(act) and m.claim != "asserts":
        m.frame = "debunk"

    # ---- a serious claim that nothing on record supports
    events = {e.lower() for s, d in zip(S, deny) if not d and not QUESTION.search(s) for e in EVENT.findall(s)
              if not re.search(NEG + r"\s+(?:\w+\s+){0,2}" + re.escape(e), s, re.I)}
    m.alarming = m.frame != "debunk" and m.claim != "denies" and bool(events) and \
        (m.pressure > 0 or len(events) >= 2 or len(events) >= 1 and bool(re.search(r"\b(?:many|dozens|hundreds|thousands|several|\d+) (?:\w+ )?(?:dead|killed|injured|trapped|died|missing)\b", plain, re.I)) or bool(BODIES.search(plain)) and m.frame == "none" and "?" not in plain or bool(PEOPLE.search(plain))) and not (OFFICIAL.search(plain) and not m.pressure)
    if m.pressure >= 2 and any(act) and m.frame == "none":
        m.alarming = True
    m.harmful = bool(PEOPLE.search(plain) and SAID.search(plain)) and m.frame in ("none", "disclosed", "fiction")
    return m

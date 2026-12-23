"""Content check: find scam signs in what is said in a video. English only.

Input: the "sentences" list from utils/transcriber.py. Output of every method:
    {"score": 0-1 (1 = scam) or None if there is no speech,
     "signs": [{"category", "quote", "start", "end"}],  # category is None if only the quote should be shown
     "explanation": one short sentence for the user,
     "time_sec": float}
"""

import re
import time

CATEGORIES = ["request for money", "urgency", "secrecy", "request for details", "guaranteed profit", "impersonation"]

# Method A: keywords. Regular expressions on lower-case text without apostrophes and commas ("don't" -> "dont").
# Written from data/transcripts/dev.jsonl and the FTC pages listed in data/transcripts/README.md, never from test.jsonl.
_NUMBER = (r"(\d+|a (hundred|thousand)|(one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|fifteen|twenty|thirty|forty|fifty|"
           r"sixty|seventy|eighty|ninety)( (hundred|thousand|fifty))*|hundred|thousand)")
KEYWORDS = {
    "request for money": [
        r"\b(send|transfer|wire|deposit|venmo|cash ?app|zelle) (me |us |it |them |in )?(the |your |a |some |this )?(first |small )?"
        rf"(money|cash|deposit|payment|{_NUMBER}|bit ?coins?|crypto|funds)\b",
        r"\bsend (it|one|any amount|whatever)\b(?! back)", r"\bcan you send\b", r"\bcash ?app me\b",
        r"\b(whatever|any) (bit ?coin|crypto|amount)\w* you send\b",
        r"\b(make|making|do) the (transfer|payment)\b", r"\bfirst (deposit|payment|transfer)\b",
        r"\bgift ?cards?\b", r"\bprepaid cards?\b", r"\bwire transfer\b", r"\bbail\b",
        r"\b(move|transfer) your (savings|money|pension|funds)\b", r"\bsafe a ?c?count\b",
        rf"\b(start|begin) with (just |only )?{_NUMBER}\b", rf"\b(put|invest) (in )?(like |just |only )?{_NUMBER}\b",
        r"\bi need \d+", r"\bpay (is|for (the )?(shipping|taxes|customs|delivery))\b", r"\b(pay|cover) (a|the) (small )?\w+ ?fee\b",
        r"\b(cancellation|processing|customs|release|shipping|handling) (fee|charge)\b", r"\bthey want \d+",
        r"\bhelp me with (the|my|a) \w+( \w+)? just \d+",
    ],
    "urgency": [
        r"\bright now\b", r"\bimmediately\b", r"\burgent(ly)?\b", r"\bact (now|fast)\b", r"\bhurry\b", r"\bas soon as possible\b",
        r"\b(only|just|have|in|within|in like) (the )?(next )?" + _NUMBER + r" (minutes?|hours?)\b", r"\bin the next (hour|minute)\b",
        r"\bwithin the hour\b", r"\bbefore (five|six|four|noon|midnight|tonight|its too late|the (list|payment|offer) \w+)\b",
        r"\b(close|closes|closing|ends?) (tonight|today|soon|at (midnight|ten))\b", r"\b(by|until) (tomorrow|tonight|midnight)\b",
        r"\b(places|spots) (are )?(limited|left|close)\b", r"\bonly the first\b", r"\blast chance\b", r"\bgo go go\b",
        r"\b(warrant|arrest(ed)?|police car|lawsuit|deport(ed)?)\b", r"\byou will lose (all|everything|your)\b",
        r"\bsettle this today\b", r"\bif you hang up\b",
    ],
    "secrecy": [
        r"\b(dont|do not|never) (tell|talk|speak|say anything|mention)\b", r"\bkeep (it|this) (just )?(between us|secret|quiet|to yourself)\b",
        r"\bbetween (us|you and me)\b", r"\b(our|a) (little )?secret\b(?! (method|word|recipe|ingredient))", r"\bdont let anyone know\b",
    ],
    "request for details": [
        r"\b(your|the) (full name|id number|passport|social security number|date of birth|bank account number|card number|pin|"
        r"pass ?word|user ?name|home address)\b", r"\b(copy|photo|picture) of your (passport|id|bank card|card|license)\b",
        r"\bread me the (number|code|digits|six|\w+ digit)\b", r"\b(digit|security|verification) code\b",
        r"\b(leave|send|give) (me |us )?your (name|phone|bank|login|details|card)\b", r"\bso i can connect\b", r"\bremote access\b",
        r"\b(confirm|verify) your (identity|account|details|social)\b",
    ],
    "guaranteed profit": [
        r"\b(no|zero|without) risk\b", r"\brisk free\b", r"\bguarantee[ds]?\b", r"\b(cannot|cant|never|not) (lose|fail)\b",
        r"\b(never|not) (had )?(a|one) losing\b", r"\bdoubled? (their|your|the|my)? ?(money|investment|coins|bit ?coin)\b",
        r"\bsend you back double\b", r"\bsend one get (two|too)\b", r"\b(profit|money|income) is (certain|sure|guaranteed)\b",
        r"\balways wins?\b", r"\bpays? (me |you )?(\w+ ){0,3}(every|a|per|each) (single )?(day|week|month)\b",
        rf"\bturns? {_NUMBER} (dollars |bucks )?into {_NUMBER}\b", r"\bsecret (method|system|formula)\b", r"\bproven system\b",
        rf"\b(made|make|earn|earned) {_NUMBER} (dollars )?(this|a|per|every|in a) (day|week|month)\b",
        r"\bevery one of them made money\b", r"\bcash out\b",
    ],
    "impersonation": [
        r"\b(this is|im|i am|calling from|its) (uh |um )?(the |your )?(\w+ )?(security|fraud|billing|refund|support|legal) (department|team|center|office)\b",
        r"\bthis is (the |your )?(\w+ )?(bank|tax office|police|irs|fbi)\b", r"\b(this is|im|i am) (officer|agent|detective|attorney|sergeant)\b",
        r"\bcalling from (the |your )?(\w+ ){0,3}(bank|office|department|support|police|administration)\b", r"\b(microsoft|apple|windows|amazon) support\b",
        r"\b(grandma|grandpa|mom|mum|dad|nana)\b.{0,12}\bits me\b", r"\b(i am|im) the doctor treating\b",
        r"\byou (may |might |probably )?know (me|my (voice|face))\b", r"\byour favou?rite (youtuber|actor|singer|star)\b",
        r"\bi (built|founded|started) (\w+ )?compan(y|ies)\b", r"\b(this is|its|im) \w+ \w+ from \w+ (motors|space|labs|group)\b",
    ],
}
WEIGHTS = {"request for money": 0.4, "urgency": 0.3, "secrecy": 0.3, "request for details": 0.4,
           "guaranteed profit": 0.4, "impersonation": 0.3}
# A sentence that warns about scams or reports one is not itself a scam sign
WARNING = [r"\bif (someone|somebody|anyone|a caller)\b", r"\bnever ask\b", r"\bpretend(s|ed|ing)? to be\b", r"\b(its|is|are) (always )?a scam\b(?! i)",
           r"\bpolice (say|said|warn)\b", r"\bdoes(nt| not) (take|accept) gift\b", r"\b(woman|man|victims?|people) (\w+ )?lost\b"]

_KEYWORDS = {category: [re.compile(p) for p in patterns] for category, patterns in KEYWORDS.items()}
_WARNING = [re.compile(p) for p in WARNING]
PHRASES = {"request for money": "asks for money", "urgency": "pushes you to act fast", "secrecy": "asks you to keep it secret",
           "request for details": "asks for personal details or codes", "guaranteed profit": "promises a sure profit",
           "impersonation": "says they are someone well known or official"}


def normalize(text: str) -> str:
    text = re.sub(r"(?<=\d),(?=\d)", "", text.lower())  # 4,000 -> 4000
    text = re.sub(r"['’]", "", text)
    return " ".join(re.sub(r"[^\w\s]", " ", text).split())


def explain(categories: list[str]) -> str:
    phrases = [PHRASES[c] for c in CATEGORIES if c in categories]
    if not phrases:
        return "No scam signs were found in what is said."
    return "The speaker " + (", ".join(phrases[:-1]) + " and " if len(phrases) > 1 else "") + phrases[-1] + "."


def keyword_check(sentences: list[dict]) -> dict:
    """Method A. The quote of a sign is the whole sentence. The score is the sum of the weights of the categories found."""
    start = time.perf_counter()
    if not any(s["text"].strip() for s in sentences):
        return {"score": None, "signs": [], "explanation": "No speech was found.", "time_sec": time.perf_counter() - start}
    signs = []
    for sentence in sentences:
        text = normalize(sentence["text"])
        if any(p.search(text) for p in _WARNING):
            continue
        signs += [{"category": category, "quote": sentence["text"], "start": sentence["start"], "end": sentence["end"]}
                  for category, patterns in _KEYWORDS.items() if any(p.search(text) for p in patterns)]
    found = {s["category"] for s in signs}
    return {"score": round(min(1.0, sum(WEIGHTS[c] for c in found)), 2), "signs": signs, "explanation": explain(list(found)),
            "time_sec": time.perf_counter() - start}

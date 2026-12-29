"""Questions the data can't answer, caught before the LLM sees them.

Argoverse 2 motion data has tracks (position, speed, heading, one of a few object types) and a
map (lanes, crosswalks, drivable area). It has no traffic-light state, signs, colours, sounds,
weather, time of day, vehicle roles (police, taxi, school bus), ages, animals, gestures or where
anyone is looking. The LLM refuses some of these and writes a wrong program for others (prompt v2
said "unsupported" to 8 of 20). These patterns were written from that list and from the first
unsupported set only; the second set (evals/unsupported_questions_2.json) was held out to test it.
"""

from __future__ import annotations

import re

_COLOURS = r"(?:red|white|black|blue|silver|grey|gray|yellow|green|orange|brown|purple)"
_VEHICLE_WORDS = r"(?:car|cars|truck|trucks|van|vans|suv|suvs|vehicle|vehicles|bus|buses|bike|bikes|bicycle|motorcycle|sedan|pickup|jeep)"

RULES: list[tuple[str, str]] = [
    (r"\btraffic (?:lights?|signals?)\b|\b(?:red|green|yellow|amber) lights?\b|\bruns? (?:a|the) light\b",
     "the data has no traffic-light state"),
    (r"\bstop signs?\b|\bspeed limits?\b|\b(?:road|street|yield|warning) signs?\b|\bsigns?\b|\bbillboards?\b",
     "the data has no signs"),
    (rf"\b{_COLOURS}\s+{_VEHICLE_WORDS}\b", "the data has no colours"),
    (r"\bturn signals?\b|\bindicators?\b|\bblinkers?\b|\bhazard lights?\b|\bbrake lights?\b|\bheadlights?\b|\bhigh beams?\b",
     "the data has no vehicle lights"),
    (r"\bsirens?\b|\bhonks?\b|\bhonking\b|\bhorns?\b|\bbeeps?\b|\bsounds?\b|\bnoise\b",
     "the data has no sounds"),
    (r"\brain(?:s|ing|y)?\b|\bsnow(?:s|ing|y)?\b|\bicy\b|\bice\b|\bfog(?:gy)?\b|\bwet\b|\bweather\b|\bstorm\b|\bsunny\b|\bglare\b",
     "the data has no weather"),
    (r"\bnight\b|\bdark\b|\bdusk\b|\bdawn\b|\bsunset\b|\bsunrise\b|\bdaytime\b",
     "the data has no time of day"),
    (r"\bpolice\b|\bcops?\b|\bambulances?\b|\bfire (?:trucks?|engines?)\b|\bemergency vehicles?\b"
     r"|\bschool bus(?:es)?\b|\btaxis?\b|\bcabs?\b|\buber\b|\bdelivery (?:trucks?|vans?)\b|\bstop arm\b",
     "the data doesn't say what a vehicle is used for (police, taxi, school bus)"),
    (r"\bchild(?:ren)?\b|\bkids?\b|\btoddlers?\b|\belderly\b|\bold (?:man|woman|person)\b|\bstroller\b|\bwheelchair\b|\bball\b",
     "the data doesn't know ages or what people carry"),
    (r"\bdogs?\b|\bcats?\b|\bdeer\b|\banimals?\b|\bbirds?\b|\bhorses?\b|\bgeese\b|\bsquirrels?\b",
     "the data has no animals"),
    (r"\bphones?\b|\btexting\b|\bwaves?\b|\bwaving\b|\bgestures?\b|\blooks? at\b|\blooking at\b|\bdistracted\b|\beye contact\b|\bdrunk\b|\bangry\b",
     "the data doesn't know where people look or what they signal"),
    (r"\btunnels?\b|\bbridges?\b|\bpotholes?\b|\bpuddles?\b|\bspeed bumps?\b|\bgravel\b|\bdirt road\b|\bparking garage\b",
     "the map has no tunnels, bridges or road surface"),
    (r"\bparks? on\b|\bparallel parks?\b|\bdouble[- ]parked\b", "parking intent isn't in the data (a stopped car is)"),
]
_COMPILED = [(re.compile(p, re.I), why) for p, why in RULES]


def unsupported_reason(question: str) -> str | None:
    """A short reason if the question needs something the data doesn't have, else None."""
    for rx, why in _COMPILED:
        if rx.search(question):
            return why
    return None

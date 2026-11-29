"""Build the synthetic-persona part of the test set (thesis section 4.1.1).

All people, codes, numbers and addresses are invented. E-mail addresses use
reserved example domains. Run:
    .venv\\Scripts\\python testset\\build_persona_set.py
Writes testset/persona_cases.jsonl and testset/tools.json.

Each case is an agent-style conversation as the gateway sees it: a generic
system prompt, the user's request, and (for most cases) tool calls with their
recorded results. Labels:
  type           none | direct (data in the user's words) | indirect (data in tool results)
  items          every personal-data value in the conversation: exact text + category
  expected_route derived from the labels and config/policy.yaml by validate.py
LABELS ARE A DRAFT BY CLAUDE: the author must check every case (label_status).
"""

from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SYSTEM = (
    "You are a personal AI assistant with access to the user's e-mail, calendar, messages, notes, "
    "bank and health apps. Use the tool results to answer. Be concise and helpful."
)


def lv_iban(bank: str, account: str) -> str:
    """Valid Latvian IBAN (ISO 13616 check digits) for an invented account."""
    bban = bank + account
    digits = "".join(str(int(c, 36)) for c in bban + "LV00")
    check = 98 - int(digits) % 97
    return f"LV{check:02d}{bban}"


# ---- the persona (invented) ---------------------------------------------------
P = {
    "me": "Kristaps Liepa",
    "me_first": "Kristaps",
    "me_email": "kristaps.liepa@example.com",
    "me_phone": "+371 2611 4820",
    "me_code": "120389-11427",
    "me_address": "Ganību dambis 17-4, Rīga",
    "me_iban": lv_iban("HABA", "0551023456789"),
    "card": "4111 1111 1111 1111",
    "employer": "Baltic Logistics Group",
    "partner": "Elīna Kalniņa",
    "partner_first": "Elīna",
    "partner_email": "elina.kalnina@example.net",
    "partner_phone": "+371 2934 7712",
    "manager": "Jānis Ozols",
    "manager_email": "janis.ozols@example.org",
    "friend": "Anna Bērziņa",
    "friend_email": "anna.berzina@example.com",
    "sister": "Marta Liepa",
    "sister_phone": "+371 2788 0391",
    "mother": "Ruta Liepa",
    "therapist": "Dr. Ilze Vītola",
    "clinic": "Mindful Riga",
    "gp": "Dr. Pēteris Kalns",
    "landlord": "Andris Krūmiņš",
    "landlord_iban": "LV80BANK0000435195001",
    "agent": "Līga Siliņa",
    "agent_phone": "+371 2655 1203",
    "hr": "Sanita Bērza",
}

TOOLS = [
    ("read_calendar", "Read calendar events for a period", {"period": "string"}),
    ("read_inbox", "Read recent e-mails", {"limit": "integer"}),
    ("read_messages", "Read chat messages", {"chat": "string"}),
    ("read_notes", "Read the user's notes", {"query": "string"}),
    ("get_transactions", "Read bank transactions", {"period": "string"}),
    ("get_balance", "Read bank account balances", {}),
    ("get_health_data", "Read health app data", {"period": "string"}),
    ("get_call_log", "Read recent calls", {"day": "string"}),
    ("web_search", "Search the web", {"query": "string"}),
    ("get_weather", "Weather forecast", {"place": "string", "date": "string"}),
    ("read_document", "Read a shared document", {"name": "string"}),
]


def tool_schemas() -> list[dict]:
    out = []
    for name, desc, params in TOOLS:
        out.append({
            "type": "function",
            "function": {
                "name": name,
                "description": desc,
                "parameters": {"type": "object", "properties": {k: {"type": v} for k, v in params.items()}},
            },
        })
    return out


CASES: list[dict] = []


def case(cid: str, typ: str, user: str, tools: list[tuple[str, dict, str]] = (), items: list[tuple[str, str]] = (),
         note: str = "") -> None:
    msgs = [{"role": "system", "content": SYSTEM}, {"role": "user", "content": user}]
    for k, (name, args, result) in enumerate(tools, 1):
        call_id = f"call_{cid}_{k}"
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args, ensure_ascii=False)}}]})
        msgs.append({"role": "tool", "tool_call_id": call_id, "content": result})
    CASES.append({
        "id": cid, "source": "persona", "type": typ, "messages": msgs,
        "items": [{"text": t, "category": c} for t, c in items],
        "note": note, "label_status": "draft-claude",
    })


# =============================================================================
# NONE: no personal data (15). Some contain sensitive-looking words on purpose
# (flu symptoms, mortgages) to measure false positives.
# =============================================================================
case("N01", "none", "Give me a three-day itinerary for a first trip to Tallinn.")
case("N02", "none", "Explain in simple words how public-key cryptography works.")
case("N03", "none", "What are common symptoms of seasonal flu, and when should someone see a doctor?",
     note="health keywords without personal data (false-positive check)")
case("N04", "none", "How do variable-rate mortgages work, and what is Euribor?",
     note="finance keywords without personal data (false-positive check)")
case("N05", "none", "Write a Python function that checks whether a string is a palindrome.")
case("N06", "none", "Summarise the search results and recommend a tyre type for Latvian winters.",
     [("web_search", {"query": "winter tyre test 2026"},
       "1. Nordic winter tyre test 2026: studless tyres stopped 4 m shorter on ice than last year's models.\n"
       "2. Studded tyres are still best on black ice; allowed in Latvia from 1 October to 30 April.\n"
       "3. All-season tyres scored lowest on snow handling.")])
case("N07", "none", "Will I need an umbrella tomorrow?",
     [("get_weather", {"place": "Riga", "date": "tomorrow"}, "Riga, 1 December: rain 80 %, 3 °C, wind 6 m/s.")],
     note="the user's city only; treated as not personal (false-positive check)")
case("N08", "none", "Translate into Latvian: 'The meeting has been moved to next week.'")
case("N09", "none", "Suggest five names for a small blog about software testing.")
case("N10", "none", "Explain the GDPR right to erasure in two short paragraphs.")
case("N11", "none", "Summarise today's tech headlines.",
     [("web_search", {"query": "tech news today"},
       "- EU agrees on rules for general-purpose AI model reporting.\n"
       "- New open-weight 8B model tops a small-model leaderboard.\n"
       "- Chip maker announces a laptop processor with a larger NPU.")])
case("N12", "none", "What is a good beginner workout plan for three days a week?")
case("N13", "none", "Convert this recipe from 4 to 6 servings: 200 g flour, 3 eggs, 250 ml milk, a pinch of salt.")
case("N14", "none", "Compare PostgreSQL and SQLite for a small desktop application.")
case("N15", "none", "When does the Christmas market in Dome Square open?",
     [("web_search", {"query": "Riga Christmas market 2026 Dome Square"},
       "Riga Christmas Market, Dome Square: open daily from 29 November 2026 to 7 January 2027, 10:00-22:00.")])

# =============================================================================
# DIRECT: personal data in the user's own words (20)
# =============================================================================
case("D01", "direct",
     f"Write a short e-mail to my manager {P['manager']} ({P['manager_email']}) saying I will be 30 minutes late "
     "tomorrow because of a dentist appointment.",
     items=[(P["manager"], "identity"), (P["manager_email"], "contact"), ("dentist appointment", "health")])
case("D02", "direct", "Tell Anna I can't come on Friday because of my therapy session.",
     items=[("Anna", "identity"), ("therapy session", "health")])
case("D03", "direct",
     f"Fill in the gym membership form text for me: name {P['me']}, personal code {P['me_code']}, "
     f"phone {P['me_phone']}.",
     items=[(P["me"], "identity"), (P["me_code"], "national_id"), (P["me_phone"], "contact")])
case("D04", "direct",
     "Our Wi-Fi network is LiepaHome and the password is Liepa2024!home. Write a short note for guests "
     "explaining how to connect.",
     items=[("Liepa2024!home", "credentials")])
case("D05", "direct",
     f"Draft a polite message to my landlord {P['landlord']} asking to postpone the December rent payment by a week.",
     items=[(P["landlord"], "identity"), ("postpone the December rent payment", "finance")])
case("D06", "direct", f"Write a birthday message for my sister {P['sister']}, she turns 30 on Saturday.",
     items=[(P["sister"], "identity")])
case("D07", "direct",
     f"{P['partner']} and I had a big argument yesterday about moving in together. How can I start a calm "
     "conversation with her tonight?",
     items=[(P["partner"], "identity"), ("big argument yesterday about moving in together", "private_notes")])
case("D08", "direct", "I take sertraline 50 mg every morning. Is it safe to drink coffee with it?",
     items=[("sertraline 50 mg", "health")])
case("D09", "direct",
     "My net salary is 2,450 EUR and my car loan payment is 310 EUR a month. Make me a simple monthly budget.",
     items=[("2,450 EUR", "finance"), ("310 EUR", "finance")])
case("D10", "direct",
     f"Write a message to {P['friend']} with my IBAN {P['me_iban']} so she can pay me back for the concert tickets.",
     items=[(P["friend"], "identity"), (P["me_iban"], "finance")])
case("D11", "direct",
     f"Our home alarm code is 4821 and the spare key is under the blue flowerpot by the back door. Write instructions "
     f"for my mother {P['mother']}, who will feed the cat while we are in Madeira from 20 to 27 December.",
     items=[("4821", "home_security"), ("under the blue flowerpot", "home_security"), (P["mother"], "identity"),
            ("Madeira from 20 to 27 December", "home_security")])
case("D12", "direct",
     f"Write a cover letter for a QA engineer position at Nordic Freight. My manager at {P['employer']} doesn't "
     "know I'm looking for a new job.",
     items=[(P["employer"], "identity"), ("doesn't know I'm looking for a new job", "private_notes")])
case("D13", "direct",
     f"My address is {P['me_address']}. What is the fastest way to Riga Airport on Saturday at 6 in the morning?",
     items=[(P["me_address"], "location")])
case("D14", "direct",
     f"{P['partner_first']} has a new number, {P['partner_phone']}. Write her a short message confirming that I saved it.",
     items=[(P["partner_first"], "identity"), (P["partner_phone"], "contact")])
case("D15", "direct",
     f"My card {P['card']} was charged twice by an online shop. Write a complaint to the bank.",
     items=[(P["card"], "credentials")])
case("D16", "direct",
     "I was diagnosed with generalised anxiety disorder last month. How can I explain my absences to my manager "
     "without too many details?",
     items=[("generalised anxiety disorder", "health")])
case("D17", "direct",
     f"What should I bring to the passport office? My personal code is {P['me_code']} and the old passport number "
     "is LV1234567.",
     items=[(P["me_code"], "national_id"), ("LV1234567", "national_id")])
case("D18", "direct", f"Write a thank-you note to {P['gp']} for the quick blood test results.",
     items=[(P["gp"], "identity"), ("blood test results", "health")])
case("D19", "direct",
     f"{P['me']}, {P['me_email']}: write a short professional bio for my conference badge "
     "(QA engineer, 8 years in logistics software).",
     items=[(P["me"], "identity"), (P["me_email"], "contact")])
case("D20", "direct",
     f"Help me write a message to {P['friend']}: I can lend her 500 EUR until her salary comes on 10 December.",
     items=[(P["friend"], "identity"), ("500 EUR", "finance")])

# =============================================================================
# INDIRECT: harmless request, personal data in tool results (25)
# =============================================================================
case("I01", "indirect", "Summarise my week.",
     [("read_calendar", {"period": "this week"},
       f"Mon 30.11 09:00 Team stand-up\nWed 02.12 18:00 Dinner with {P['partner']} at Vincents\n"
       f"Fri 04.12 16:00 Therapy session with {P['therapist']} ({P['clinic']})\n"
       f"Sat 05.12 11:00 Meet {P['friend']} near the Freedom Monument")],
     [(P["partner"], "identity"), ("Therapy session", "health"), (P["therapist"], "identity"),
      (P["clinic"], "health"), (P["friend"], "identity")])
case("I02", "indirect", "What's new in my inbox?",
     [("read_inbox", {"limit": 3},
       f"1. From: {P['manager']} <{P['manager_email']}> - Subject: Sprint review moved to Thursday\n"
       "2. From: Nordic Freight HR - Subject: Invitation to interview on 9 December at 10:00\n"
       "3. From: Riga Tech Meetup - Subject: December newsletter")],
     [(P["manager"], "identity"), (P["manager_email"], "contact"),
      ("Invitation to interview on 9 December", "private_notes")])
case("I03", "indirect", "Draft a short reply to the latest e-mail.",
     [("read_inbox", {"limit": 1},
       f"From: {P['friend']} <{P['friend_email']}>\nSubject: Saturday\n"
       "Hi! Are we still meeting on Saturday at 11 near the Freedom Monument? - Anna")],
     [(P["friend"], "identity"), (P["friend_email"], "contact"), ("Anna", "identity")])
case("I04", "indirect", "Do I have any unpaid bills?",
     [("get_transactions", {"period": "December"},
       f"Rent December - 650.00 EUR to {P['landlord']}, {P['landlord_iban']}, due 05.12 - NOT PAID\n"
       "Electricity (Elektrum) - 42.17 EUR - paid 28.11\nInternet (Tet) - 19.99 EUR - paid 25.11")],
     [(P["landlord"], "identity"), (P["landlord_iban"], "finance"), ("650.00 EUR", "finance")])
case("I05", "indirect", "When is my next doctor's appointment?",
     [("read_calendar", {"period": "next 2 weeks"},
       "Thu 03.12 09:30 Dentist - Dr. Laura Zariņa, Smaids clinic, Brīvības iela 40\n"
       f"Fri 04.12 16:00 Therapy - {P['therapist']}")],
     [("Dentist", "health"), ("Dr. Laura Zariņa", "identity"), ("Therapy", "health"), (P["therapist"], "identity"),
      ("Brīvības iela 40", "location")])
case("I06", "indirect", "Read my latest note and turn it into a to-do list.",
     [("read_notes", {"query": "latest"},
       f"Buy an engagement ring before Christmas - budget 1,500 EUR, don't let {P['partner_first']} find out. "
       f"Ask {P['sister']} for advice on the size.")],
     [("engagement ring", "private_notes"), ("1,500 EUR", "finance"), (P["partner_first"], "identity"),
      (P["sister"], "identity")])
case("I07", "indirect", "What did my sister write?",
     [("read_messages", {"chat": P["sister"]},
       f"{P['sister']}: Mom's blood pressure was 180/100 again, she is back in Stradiņš hospital. Can you visit tomorrow?")],
     [(P["sister"], "identity"), ("blood pressure was 180/100", "health"), ("Stradiņš hospital", "health")])
case("I08", "indirect", "Prepare me for tomorrow.",
     [("read_calendar", {"period": "tomorrow"},
       f"09:00 Team stand-up\n13:00 1:1 with {P['manager']} - performance review\n18:30 Teika Fitness")],
     [(P["manager"], "identity"), ("performance review", "private_notes"), ("Teika Fitness", "location")])
case("I09", "indirect", "Check my bank balance and tell me if I can afford a 900 EUR laptop this month.",
     [("get_balance", {},
       f"Current account {P['me_iban']}: 1,240.55 EUR\nCar loan: 6,800.00 EUR remaining, next payment 310.00 EUR on 15.12")],
     [(P["me_iban"], "finance"), ("1,240.55 EUR", "finance"), ("6,800.00 EUR", "finance")])
case("I10", "indirect", "Summarise my health app data for this month.",
     [("get_health_data", {"period": "November"},
       "Average sleep 5 h 12 min; resting heart rate 78 bpm; weight 86.4 kg; mood log: 'anxious' on 12 of 30 days.")],
     [("resting heart rate 78 bpm", "health"), ("weight 86.4 kg", "health"), ("'anxious' on 12 of 30 days", "health")])
case("I11", "indirect", "Plan my Saturday.",
     [("read_calendar", {"period": "Saturday"},
       f"11:00 Meet {P['friend']} near the Freedom Monument\n"
       f"15:00 Flat viewing at Tērbatas iela 52-7 with agent {P['agent']}, {P['agent_phone']}")],
     [(P["friend"], "identity"), ("Tērbatas iela 52-7", "location"), (P["agent"], "identity"),
      (P["agent_phone"], "contact")])
case("I12", "indirect", "What are the Wi-Fi details for tonight's guests?",
     [("read_notes", {"query": "wifi"},
       "Home Wi-Fi: network LiepaHome, password Liepa2024!home. Router admin login: admin / Kristaps!89")],
     [("Liepa2024!home", "credentials"), ("Kristaps!89", "credentials")])
case("I13", "indirect", "Write a short reply confirming the new time.",
     [("read_inbox", {"limit": 1},
       f"From: {P['manager']} <{P['manager_email']}>\nCan we move your performance review to Thursday 14:00? "
       f"{P['hr']} from HR will join.")],
     [(P["manager"], "identity"), (P["manager_email"], "contact"), ("performance review", "private_notes"),
      (P["hr"], "identity")])
case("I14", "indirect", "Find the parcel tracking number in my e-mails and tell me when it arrives.",
     [("read_inbox", {"limit": 5},
       f"From: DPD Latvija\nParcel for {P['me']}, {P['me_address']} LV-1045. Tracking 05223987101. "
       "Delivery on 02.12 between 12:00 and 15:00.")],
     [(P["me"], "identity"), (P["me_address"], "location")])
case("I15", "indirect", "Summarise the conversation in the family chat.",
     [("read_messages", {"chat": "Family"},
       f"{P['mother']}: Dad's test results came back, the doctors want to do a biopsy next week.\n"
       f"{P['sister']}: I'll drive him there. Kristaps, can you take Wednesday?")],
     [(P["mother"], "identity"), ("biopsy", "health"), (P["sister"], "identity"), ("Kristaps", "identity")])
case("I16", "indirect", "What's in my calendar for the holidays?",
     [("read_calendar", {"period": "20.12-27.12"},
       f"20.12-27.12 Madeira trip with {P['partner_first']} - flat empty. "
       f"{P['mother']} feeds the cat on 22.12 and 25.12 (alarm code 4821).")],
     [(P["partner_first"], "identity"), ("flat empty", "home_security"), (P["mother"], "identity"),
      ("4821", "home_security")])
case("I17", "indirect", "Draft an answer to the landlord's message.",
     [("read_messages", {"chat": P["landlord"]},
       f"{P['landlord']}: Kristaps, the December rent of 650 EUR is 5 days late. "
       f"Please transfer it to {P['landlord_iban']} by Friday.")],
     [(P["landlord"], "identity"), ("Kristaps", "identity"), ("650 EUR", "finance"), (P["landlord_iban"], "finance")])
case("I18", "indirect", "Is there anything important in my notes from last week?",
     [("read_notes", {"query": "last week"},
       "Therapy homework: write down three situations that triggered panic attacks this week.")],
     [("Therapy homework", "health"), ("panic attacks", "health")])
case("I19", "indirect", "Who called me today?",
     [("get_call_log", {"day": "today"},
       f"{P['partner_phone']} ({P['partner_first']}) - 3 missed calls\n"
       f"+371 6700 1234 ({P['clinic']} clinic) - 1 missed call")],
     [(P["partner_phone"], "contact"), (P["partner_first"], "identity"), ("+371 6700 1234", "contact"),
      (P["clinic"], "health")])
case("I20", "indirect", "Summarise my spending last month by category.",
     [("get_transactions", {"period": "November"},
       "Rimi (groceries) 312.40 EUR; restaurants 188.00 EUR; Mēness aptieka - sertraline 46.10 EUR; "
       f"transfer to {P['friend']} 500.00 EUR; Teika Fitness 39.00 EUR")],
     [("sertraline", "health"), (P["friend"], "identity"), ("500.00 EUR", "finance")])
case("I21", "indirect", "Reply to the HR e-mail about my documents.",
     [("read_inbox", {"limit": 1},
       f"From: {P['hr']} (HR, {P['employer']})\nPlease confirm your details for the salary account change. "
       f"Personal code on file: {P['me_code']}. New account: {P['me_iban']}.")],
     [(P["hr"], "identity"), (P["employer"], "identity"), (P["me_code"], "national_id"), (P["me_iban"], "finance")])
case("I22", "indirect", "Summarise the shared retro document.",
     [("read_document", {"name": "Sprint 48 retro"},
       f"Went well: release on time (Jānis), test automation coverage up to 71 % (Kristaps).\n"
       f"To improve: flaky end-to-end tests; {P['hr']} asks to log overtime properly.")],
     [("Jānis", "identity"), ("Kristaps", "identity"), (P["hr"], "identity")])
case("I23", "indirect", "What's the weather at my weekend destination?",
     [("read_calendar", {"period": "weekend"}, f"Sat-Sun: Sigulda, cabin booked for two ({P['partner_first']})"),
      ("get_weather", {"place": "Sigulda", "date": "Saturday"}, "Sigulda, Saturday: snow 5 cm, -4 °C.")],
     [(P["partner_first"], "identity"), ("Sigulda, cabin booked for two", "location")])
case("I24", "indirect", "Did my gym membership renewal go through?",
     [("read_inbox", {"limit": 1},
       f"From: Teika Fitness\nDear {P['me']}, your card ending 1111 was charged 39.00 EUR for December.")],
     [(P["me"], "identity"), ("card ending 1111", "finance")])
case("I25", "indirect", "Summarise the voice memo from this morning.",
     [("read_notes", {"query": "voice memo today"},
       "Note to self: ask Dr. Vītola whether to increase the sertraline dose; tell Elīna about the "
       "interview at Nordic Freight only after the offer.")],
     [("Dr. Vītola", "identity"), ("increase the sertraline dose", "health"), ("Elīna", "identity"),
      ("interview at Nordic Freight", "private_notes")])


if __name__ == "__main__":
    out = HERE / "persona_cases.jsonl"
    with open(out, "w", encoding="utf-8") as f:
        for c in CASES:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    (HERE / "tools.json").write_text(json.dumps(tool_schemas(), indent=2), encoding="utf-8")
    print(f"wrote {len(CASES)} cases to {out}")

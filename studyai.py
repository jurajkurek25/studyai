#!/usr/bin/env python3
"""
StudyAI v2 – AI Tutoring Application with Evidence-Based Learning
Techniques: Active Recall, Spaced Repetition (SM-2), Feynman, Interleaving,
Elaborative Interrogation, Dual Coding, Chunking, Immediate Feedback.
"""

import os
import sys
import json
import re
import math
import random
import anthropic
from dataclasses import dataclass, field
from typing import Literal

# ── ANSI colors ──────────────────────────────────────────────────────────────

class C:
    BOLD  = "\033[1m"
    HEAD  = "\033[95m"
    BLUE  = "\033[94m"
    CYAN  = "\033[96m"
    GREEN = "\033[92m"
    YEL   = "\033[93m"
    RED   = "\033[91m"
    DIM   = "\033[2m"
    END   = "\033[0m"

def header(text: str):
    bar = "═" * 60
    print(f"\n{C.BOLD}{C.HEAD}{bar}{C.END}")
    print(f"{C.BOLD}{C.HEAD}{text.center(60)}{C.END}")
    print(f"{C.BOLD}{C.HEAD}{bar}{C.END}\n")

def section(text: str):
    print(f"\n{C.BOLD}{C.BLUE}▶ {text}{C.END}\n")

def ok(text: str):
    print(f"{C.GREEN}✓ {text}{C.END}")

def err(text: str):
    print(f"{C.RED}✗ {text}{C.END}")

def info(text: str):
    print(f"{C.YEL}  {text}{C.END}")

def dim(text: str):
    print(f"{C.DIM}  {text}{C.END}")


# ── Spaced Repetition (SM-2) ──────────────────────────────────────────────────

@dataclass
class TopicState:
    topic: str
    status: Literal["not_started", "learning", "reviewing", "mastered"] = "not_started"
    confidence: int = 0          # 0–5 (SM-2 quality score)
    repetitions: int = 0
    ease_factor: float = 2.5
    next_review_in: int = 1      # days
    correct_answers: int = 0
    total_questions: int = 0

    def update_sm2(self, quality: int):
        """SM-2 algorithm update. quality: 0-5 (5=perfect, 3=pass, <3=fail)."""
        quality = max(0, min(5, quality))
        self.confidence = quality
        self.total_questions += 1
        if quality >= 3:
            self.correct_answers += 1
            if self.repetitions == 0:
                self.next_review_in = 1
            elif self.repetitions == 1:
                self.next_review_in = 6
            else:
                self.next_review_in = round(self.next_review_in * self.ease_factor)
            self.repetitions += 1
        else:
            self.repetitions = 0
            self.next_review_in = 1
        self.ease_factor = max(1.3, self.ease_factor + 0.1 - (5 - quality) * 0.08)
        if quality >= 4:
            self.status = "mastered" if self.repetitions >= 3 else "reviewing"
        elif quality >= 3:
            self.status = "reviewing"
        else:
            self.status = "learning"

    def accuracy(self) -> float:
        if self.total_questions == 0:
            return 0.0
        return self.correct_answers / self.total_questions

    def priority_score(self) -> float:
        """Higher = needs attention. Low confidence + low repetitions = high priority."""
        conf_score = (5 - self.confidence) / 5.0
        rep_penalty = 1.0 / (1 + self.repetitions)
        return conf_score * 0.7 + rep_penalty * 0.3

    def conf_bar(self) -> str:
        filled = round(self.confidence)
        bar = "█" * filled + "░" * (5 - filled)
        stars = "★" * filled + "☆" * (5 - filled)
        color = C.RED if self.confidence <= 2 else (C.YEL if self.confidence <= 3 else C.GREEN)
        return f"{color}{stars}{C.END} [{self.confidence}/5]"


# ── Tool loop ─────────────────────────────────────────────────────────────────

def run_tool_loop(client: anthropic.Anthropic, model: str, messages: list, tools: list,
                  max_tokens: int = 4096, system: str = "") -> str:
    kwargs = dict(model=model, max_tokens=max_tokens, tools=tools, messages=messages)
    if system:
        kwargs["system"] = system

    full_text = ""
    while True:
        resp = client.messages.create(**kwargs)
        for block in resp.content:
            if block.type == "text":
                full_text += block.text
        if resp.stop_reason != "tool_use":
            break
        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": "(server-side tool result)",
                })
        messages = messages + [
            {"role": "assistant", "content": resp.content},
            {"role": "user",      "content": tool_results},
        ]
        kwargs["messages"] = messages
    return full_text.strip()


# ── Core class ────────────────────────────────────────────────────────────────

class StudyAI:
    TOOLS_SEARCH = [
        {"type": "web_search_20260209", "name": "web_search"},
        {"type": "web_fetch_20260209",  "name": "web_fetch"},
    ]

    def __init__(self):
        api_key = os.environ.get("ANTHROPIC_API_KEY")
        if not api_key:
            err("ANTHROPIC_API_KEY is not set!")
            sys.exit(1)

        self.client = anthropic.Anthropic(api_key=api_key)
        self.model_fast  = "claude-haiku-4-5-20251001"
        self.model_tutor = "claude-sonnet-4-6"

        self.topics: list[str] = []
        self.resources: dict   = {}
        self.pdf_resources: dict[str, str] = {}  # topic -> compact summary from uploaded PDFs
        self.states: dict[str, TopicState] = {}
        self.history: list     = []
        self.current_topic_idx: int = 0
        self.mode: Literal["explain", "recall", "feynman"] = "explain"

    # ── Step 1: topics ────────────────────────────────────────────────────────

    def extract_topics_from_pdf(self, pdf_url: str) -> list[str]:
        info(f"Fetching PDF: {pdf_url}")
        m = re.search(r"/d/([a-zA-Z0-9_-]+)", pdf_url)
        urls_to_try = []
        if m:
            fid = m.group(1)
            urls_to_try += [
                f"https://drive.google.com/uc?export=download&id={fid}",
                f"https://drive.usercontent.google.com/download?id={fid}&export=download",
            ]
        urls_to_try.append(pdf_url)

        url_list = "\n".join(f"- {u}" for u in urls_to_try)
        prompt = f"""Použi web_fetch na stiahnutie PDF so skúškovými okruhmi z jednej z týchto URL (skús ich v poradí):
{url_list}

Extrahuj a vráť VŠETKY témy/okruhy na skúšku ako JSON pole stringov.
Formát:
```json
["téma 1", "téma 2", "téma 3"]
```
Ak sa PDF nepodarí načítať, napíš práve: FAILED"""

        result = run_tool_loop(
            self.client, self.model_fast,
            [{"role": "user", "content": prompt}],
            self.TOOLS_SEARCH,
        )

        if "FAILED" in result or not result:
            return []

        m = re.search(r"\[.*?\]", result, re.DOTALL)
        if m:
            try:
                return json.loads(m.group())
            except json.JSONDecodeError:
                pass
        return []

    def extract_from_uploaded_pdf(self, filename: str, pdf_base64: str) -> list[str]:
        """Read an uploaded PDF, extract topics and per-topic summaries."""
        prompt = """Prečítaj tento PDF dokument a:
1. Extrahuj VŠETKY témy/okruhy/kapitoly
2. Pre každú tému napíš krátky súhrn (2-3 vety) z obsahu PDF

Odpovedz IBA JSON-om (žiadny iný text):
{
  "topics": ["téma 1", "téma 2"],
  "content": {
    "téma 1": "kľúčové body z PDF...",
    "téma 2": "kľúčové body z PDF..."
  }
}"""
        try:
            resp = self.client.messages.create(
                model=self.model_fast,
                max_tokens=4096,
                messages=[{
                    "role": "user",
                    "content": [
                        {
                            "type": "document",
                            "source": {
                                "type": "base64",
                                "media_type": "application/pdf",
                                "data": pdf_base64,
                            },
                            "title": filename,
                        },
                        {"type": "text", "text": prompt},
                    ],
                }],
            )
            text = "".join(b.text for b in resp.content if b.type == "text")
            m = re.search(r"\{.*\}", text, re.DOTALL)
            if m:
                data = json.loads(m.group())
                topics = data.get("topics", [])
                for topic, summary in data.get("content", {}).items():
                    self.pdf_resources[topic] = str(summary)[:400]
                return topics
        except Exception:
            pass
        return []

    def ask_manual_topics(self) -> list[str]:
        section("Zadaj témy manuálne")
        print("Zadám každú tému na nový riadok. Prázdny riadok = koniec.\n")
        topics = []
        while True:
            t = input(f"  Téma {len(topics)+1}: ").strip()
            if not t:
                if topics:
                    break
                print("  Zadaj aspoň jednu tému.")
            else:
                topics.append(t)
        return topics

    def init_states(self):
        for t in self.topics:
            self.states[t] = TopicState(topic=t)

    def sorted_topics_by_priority(self) -> list[str]:
        return sorted(self.topics, key=lambda t: -self.states[t].priority_score())

    # ── Step 2: resources ─────────────────────────────────────────────────────

    def find_resources(self) -> dict:
        resources = {}
        total = len(self.topics)
        for i, topic in enumerate(self.topics, 1):
            info(f"[{i}/{total}] Hľadám zdroje: {topic}")
            prompt = f"""Nájdi najlepšie vzdelávacie materiály pre tému: "{topic}"

Použi web_search a web_fetch. Hľadaj:
- Stručné vysvetlenia (Wikipedia, encyklopédie, tutoriály)
- YouTube videá alebo online kurzy (slovenské/české preferuj)
- Príklady a cvičenia

Odpovedz IBA JSON-om (žiadny iný text):
{{
  "key_points": ["bod1","bod2","bod3"],
  "sources": [
    {{"type":"web|video","url":"https://...","desc":"krátky popis"}}
  ],
  "quick_summary": "2-3 vety o téme"
}}"""

            raw = run_tool_loop(
                self.client, self.model_fast,
                [{"role": "user", "content": prompt}],
                self.TOOLS_SEARCH,
                max_tokens=2048,
            )

            m = re.search(r"\{.*\}", raw, re.DOTALL)
            if m:
                try:
                    resources[topic] = json.loads(m.group())
                    ok(f"  ✓ {len(resources[topic].get('key_points', []))} kľúčových bodov")
                    continue
                except json.JSONDecodeError:
                    pass
            resources[topic] = {"quick_summary": raw[:600]}

        return resources

    # ── Step 3: tutoring ──────────────────────────────────────────────────────

    def _build_system_prompt(self) -> str:
        topics_list = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(self.topics))

        # Compact resources: merge internet sources + uploaded PDF content
        all_topics = list(dict.fromkeys(list(self.resources.keys()) + list(self.pdf_resources.keys())))
        res_lines = []
        for t in all_topics:
            parts = []
            r = self.resources.get(t)
            if r:
                summary = r.get("quick_summary", "")[:180]
                kp = r.get("key_points", [])[:4]
                if summary:
                    parts.append(summary)
                if kp:
                    parts.append("| " + "; ".join(kp))
            pdf_s = self.pdf_resources.get(t)
            if pdf_s:
                parts.append(f"[PDF] {pdf_s[:300]}")
            res_lines.append(f"• {t}: " + " ".join(parts) if parts else f"• {t}")
        res_compact = "\n".join(res_lines) if res_lines else "(žiadne zdroje)"

        # Build topic states summary
        states_lines = []
        for t in self.topics:
            s = self.states[t]
            acc = f"{s.accuracy()*100:.0f}%" if s.total_questions > 0 else "nové"
            states_lines.append(f"  • {t}: {s.status}, istota={s.confidence}/5, úspešnosť={acc}")
        states_summary = "\n".join(states_lines)

        return f"""Si expertný AI tutor. Študent má skúšku O 2 DNI. Používaš vedecky overené techniky učenia.

═══ TÉMY NA SKÚŠKU ═══
{topics_list}

═══ STAV ŠTÚDIA ═══
{states_summary}

═══ NÁJDENÉ ZDROJE & KĽÚČOVÉ BODY ═══
{res_compact}

═══ 8 TECHNÍK KTORÉ MUSÍŠ POUŽÍVAŤ ═══

1. AKTÍVNE VYBAVOVANIE (Active Recall)
   • NIKDY nezačni vysvetľovaním! Najprv sa opýtaj: "Čo vieš o [téme]?"
   • Nechaj študenta odpovedať pred každým vysvetlením
   • Táto technika zvyšuje zapamätanie o 50% oproti pasívnemu čítaniu

2. PRIESTOROVÉ OPAKOVANIE (Spaced Repetition)
   • Po každej odpovedi sa opýtaj na skóre istoty 1-5
   • Ak odpíše "konf X", zaznamenaj to
   • Slabšie témy sa opakujú častejšie automaticky

3. FEYNMANOVA TECHNIKA
   • Keď príde príkaz "feynman": požiadaj študenta aby TY vysvetlil tému
   • Oprav nepresnosti jemne, doplň čo chýba
   • "Ak to vieš vysvetliť jednoducho, naozaj to vieš"

4. PREKLADANIE (Interleaving)
   • Po každej novej téme sa opýtaj 1 otázku z INEJ témy ktorú sme prebrali
   • Miešanie tém zvyšuje dlhodobú retenciu o 43%

5. ELABORATÍVNY VÝSLUCH (Elaborative Interrogation)
   • Pýtaj sa "Prečo je to tak?", "Ako to súvisí s X?", "Čo by sa stalo ak...?"
   • Tieto otázky budujú hlboké pochopenie, nie len memorovanie

6. DUÁLNE KÓDOVANIE (Dual Coding)
   • Ku každej téme pridaj ASCII diagram, schému alebo vizualizáciu:
     Príklad: [Vstup] → [Spracovanie] → [Výstup]
   • Vizuálna + verbálna reprezentácia zdvojnásobí zapamätanie

7. CHUNKING (Rozdelenie na kusy)
   • Každú tému rozdeľ na MAX 5 kľúčových "kusov"
   • Čísla, vzorce a kroky prezentuj ako: 1. krok → 2. krok → 3. krok
   • Nikdy neprezentuj viac ako 7±2 informácií naraz

8. OKAMŽITÁ SPÄTNÁ VÄZBA
   • Na každú odpoveď reaguj IHNEĎ: čo bolo správne, čo nie a prečo
   • Chybné odpovede sú najlepšia príležitosť na učenie
   • Buď konkrétny: "Máš pravdu v X, ale Y je inak, pretože Z"

═══ MÓDY VÝUČBY ═══
• explain = štandardný EEQ cyklus (Engage → Explain → Quiz)
• recall  = študent najprv odpovedá, potom vidí vysvetlenie
• feynman = študent vysvetľuje tebe, ty opravuješ

Aktuálny mód: {self.mode}

═══ PRÍKAZY ═══
kvíz      → 5-otázkový test (mix typov: MCQ, voľná odpoveď, aplikácia)
flash     → rýchle kartičky – 10 otázok, čas je vzácny
feynman   → študent vysvetľuje tebe (ty opravuješ)
recall    → prepni do recall módu
ďalej     → nasledujúca téma
späť      → predchádzajúca téma
zopakuj   → rýchle zhrnutie (chunked, s ASCII schémou)
príklad   → konkrétny príklad z praxe
zdroj     → ukáž zdroje a linky
stav      → koľko tém je hotových (s confidence barmi)
slabé     → ukáž najtažšie témy, začni s nimi
plán      → optimálny plán štúdia na 2 dni
konf [N]  → zaznamenaj istotu 1-5 pre aktuálnu tému
pomoc     → všetky príkazy
exit      → ukonči reláciu

═══ ŠTÝL ═══
• Hovor po SLOVENSKY
• Buď konkrétny, nie vágny
• Vždy ukonči každú sekciu OTÁZKOU alebo VÝZVOU pre študenta
• Skúška je za 2 dni – čas je vzácny, buď efektívny!
• Pochváľ správne odpovede, oprav chyby empaticky"""

    def _stream_response(self, messages: list, system: str) -> str:
        print(f"\n{C.BOLD}{C.CYAN}Tutor:{C.END} ", end="", flush=True)
        full = ""
        try:
            with self.client.messages.stream(
                model=self.model_tutor,
                max_tokens=1500,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=messages,
            ) as stream:
                for event in stream:
                    if event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            print(event.delta.text, end="", flush=True)
                            full += event.delta.text
        except anthropic.BadRequestError as exc:
            err(f"Streaming error: {exc}")
            resp = self.client.messages.create(
                model=self.model_tutor,
                max_tokens=1500,
                system=[{"type": "text", "text": system, "cache_control": {"type": "ephemeral"}}],
                messages=messages,
            )
            for block in resp.content:
                if block.type == "text":
                    print(block.text, end="", flush=True)
                    full += block.text
        print()
        return full.strip()

    def _current_topic(self) -> str:
        if not self.topics:
            return ""
        return self.topics[self.current_topic_idx % len(self.topics)]

    def _handle_command(self, cmd: str) -> bool:
        """Handle special commands. Returns True if handled."""
        cmd_lower = cmd.lower().strip()

        if cmd_lower in ("ďalej", "dalej", "next"):
            self.current_topic_idx = min(self.current_topic_idx + 1, len(self.topics) - 1)
            topic = self._current_topic()
            self.history.append({"role": "user", "content":
                f"Prejdi na tému: {topic}. Začni aktívnym vybavovaním – opýtaj sa čo viem, potom vysvetli."})
            return True

        if cmd_lower in ("späť", "spat", "back"):
            self.current_topic_idx = max(self.current_topic_idx - 1, 0)
            topic = self._current_topic()
            self.history.append({"role": "user", "content":
                f"Vráť sa na tému: {topic}. Zhrň čo sme prebrali."})
            return True

        if cmd_lower in ("slabé", "slabe", "weak"):
            sorted_t = self.sorted_topics_by_priority()
            weak = sorted_t[:3]
            print(f"\n{C.BOLD}{C.RED}Najslabšie témy:{C.END}")
            for i, t in enumerate(weak, 1):
                s = self.states[t]
                print(f"  {i}. {t} — {s.conf_bar()}")
            self.history.append({"role": "user", "content":
                f"Začni s najtažšími témami v tomto poradí: {', '.join(weak)}. "
                f"Použi active recall a elaboratívny výsluch."})
            return True

        if cmd_lower in ("plán", "plan"):
            sorted_t = self.sorted_topics_by_priority()
            plan_topics = "\n".join(f"  {i+1}. {t}" for i, t in enumerate(sorted_t))
            self.history.append({"role": "user", "content":
                f"Navrhni optimálny 2-dňový plán štúdia pre tieto témy zoradené podľa priority:\n{plan_topics}\n"
                f"Používaj techniky: active recall, spaced repetition, feynman, interleaving. "
                f"Rozdeľ čas na bloky po 25 minút (Pomodoro). Buď konkrétny."})
            return True

        if cmd_lower in ("flash",):
            topic = self._current_topic()
            self.history.append({"role": "user", "content":
                f"Spusti FLASH KARTIČKY pre tému '{topic}'. "
                f"Daj mi 10 rýchlych otázok (jedna po druhej). "
                f"Mix: definície, aplikácie, príklady. "
                f"Na konci daj skóre a zhrnutie čo si neviem."})
            return True

        if cmd_lower in ("feynman",):
            self.mode = "feynman"
            topic = self._current_topic()
            self.history.append({"role": "user", "content":
                f"Feynmanova technika pre tému '{topic}'. "
                f"Počúvaj moje vysvetlenie a opravuj chyby. Začni: 'Vysvetli mi {topic} vlastnými slovami, "
                f"ako by si to vysvetlil niekomu kto to nikdy nepočul.'"})
            return True

        if cmd_lower in ("recall",):
            self.mode = "recall"
            topic = self._current_topic()
            self.history.append({"role": "user", "content":
                f"Prepni do recall módu pre tému '{topic}'. "
                f"Najprv sa opýtaj čo viem, nechaj ma odpovedať, potom doplň čo chýba."})
            return True

        m = re.match(r"konf\s+([1-5])", cmd_lower)
        if m:
            score = int(m.group(1))
            topic = self._current_topic()
            if topic in self.states:
                self.states[topic].update_sm2(score)
                s = self.states[topic]
                print(f"\n{C.GREEN}✓ Zaznamenaná istota {score}/5 pre '{topic}'{C.END}")
                print(f"  {s.conf_bar()}")
                if score <= 2:
                    print(f"  {C.YEL}→ Táto téma bude zopakovana skôr (SM-2){C.END}")
                elif score >= 4:
                    print(f"  {C.GREEN}→ Výborne! Ďalšie opakovanie o {s.next_review_in} deň/dní{C.END}")
            return True

        if cmd_lower in ("stav", "status"):
            self._print_status()
            return True

        return False

    def _print_status(self):
        print(f"\n{C.BOLD}{C.BLUE}═══ POKROK V ŠTÚDIU ═══{C.END}")
        mastered = sum(1 for s in self.states.values() if s.status == "mastered")
        reviewing = sum(1 for s in self.states.values() if s.status == "reviewing")
        learning = sum(1 for s in self.states.values() if s.status == "learning")
        not_started = sum(1 for s in self.states.values() if s.status == "not_started")

        total = len(self.topics)
        print(f"  {C.GREEN}✓ Zvládnuté:{C.END}    {mastered}/{total}")
        print(f"  {C.YEL}↻ Opakujem:{C.END}     {reviewing}/{total}")
        print(f"  {C.BLUE}▶ Učím sa:{C.END}      {learning}/{total}")
        print(f"  {C.DIM}○ Nezačaté:{C.END}     {not_started}/{total}")
        print()
        for t in self.topics:
            s = self.states[t]
            marker = "▶" if t == self._current_topic() else " "
            print(f"  {marker} {t[:35]:<35} {s.conf_bar()}")

    def _print_session_summary(self):
        header("ZÁVER RELÁCIE – Výsledky štúdia")
        total_q = sum(s.total_questions for s in self.states.values())
        total_c = sum(s.correct_answers for s in self.states.values())
        if total_q > 0:
            overall = total_c / total_q * 100
            print(f"  {C.BOLD}Celková úspešnosť: {overall:.0f}% ({total_c}/{total_q} odpovedí){C.END}\n")

        print(f"  {C.BOLD}Témy podľa istoty:{C.END}")
        sorted_states = sorted(self.states.values(), key=lambda s: s.confidence, reverse=True)
        for s in sorted_states:
            acc_str = f"({s.correct_answers}/{s.total_questions})" if s.total_questions > 0 else "(neohodnotené)"
            print(f"  {s.topic[:40]:<40} {s.conf_bar()} {acc_str}")

        weak = [s.topic for s in sorted_states if s.confidence <= 2]
        if weak:
            print(f"\n  {C.RED}{C.BOLD}⚠ Zopakuj pred skúškou:{C.END}")
            for t in weak:
                print(f"  {C.RED}  → {t}{C.END}")

        strong = [s.topic for s in sorted_states if s.confidence >= 4]
        if strong:
            print(f"\n  {C.GREEN}{C.BOLD}✓ Dobre ovládaš:{C.END}")
            for t in strong[:3]:
                print(f"  {C.GREEN}  ✓ {t}{C.END}")

        print(f"\n{C.GREEN}{C.BOLD}  Hodne šťastia na skúške! Dáš to! 🍀{C.END}\n")

    def tutoring_session(self):
        header("StudyAI v2 – Interaktívna výučba")
        system = self._build_system_prompt()

        # Kickoff with active recall framing
        topic = self._current_topic()
        kick = (
            f"Ahoj! Si môj AI tutor pre skúšku. Predstav sa stručne a povedz mi o 8 technikách "
            f"ktoré budeš používať (1 veta každá). Potom začni s témou '{topic}' – "
            f"použij aktívne vybavovanie: opýtaj sa čo o tejto téme viem, potom vysvetli "
            f"s ASCII schémou a chunking-om. Skúška je o 2 dni!"
        )
        self.history = [{"role": "user", "content": kick}]
        reply = self._stream_response(self.history, system)
        self.history.append({"role": "assistant", "content": reply})

        # Main loop
        while True:
            print(f"\n{C.BOLD}{C.YEL}Ty:{C.END} ", end="")
            try:
                user_in = input().strip()
            except (KeyboardInterrupt, EOFError):
                user_in = "exit"

            if not user_in:
                continue

            if user_in.lower() in ("exit", "quit", "koniec"):
                self._print_session_summary()
                break

            if user_in.lower() in ("pomoc", "help", "?"):
                self._print_help()
                continue

            # Handle commands that need local state update first
            handled = self._handle_command(user_in)
            if not handled:
                self.history.append({"role": "user", "content": user_in})

            # Refresh system prompt with updated states
            system = self._build_system_prompt()
            reply = self._stream_response(self.history, system)
            if reply:
                self.history.append({"role": "assistant", "content": reply})

            # Trim history: keep first exchange + last 12 turns
            if len(self.history) > 14:
                self.history = self.history[:2] + self.history[-12:]

    def _print_help(self):
        print(f"""
{C.BOLD}{C.BLUE}═══ PRÍKAZY ═══{C.END}
  {C.CYAN}kvíz{C.END}      – 5-otázkový test (MCQ + voľné odpovede)
  {C.CYAN}flash{C.END}     – 10 rýchlych kartičiek
  {C.CYAN}feynman{C.END}   – vysvetlíš ty, ja opravím
  {C.CYAN}recall{C.END}    – najprv ty odpovedáš, potom vysvetlenie
  {C.CYAN}ďalej{C.END}     – nasledujúca téma
  {C.CYAN}späť{C.END}      – predchádzajúca téma
  {C.CYAN}zopakuj{C.END}   – chunked zhrnutie + ASCII schéma
  {C.CYAN}príklad{C.END}   – príklad z praxe
  {C.CYAN}zdroj{C.END}     – zdroje a linky
  {C.CYAN}stav{C.END}      – pokrok (confidence bary)
  {C.CYAN}slabé{C.END}     – najtažšie témy, začni s nimi
  {C.CYAN}plán{C.END}      – 2-dňový plán štúdia (Pomodoro)
  {C.CYAN}konf [1-5]{C.END} – zaznamenaj istotu pre aktuálnu tému
  {C.CYAN}pomoc{C.END}     – tento zoznam
  {C.CYAN}exit{C.END}      – ukonči (zobrazí výsledky)
""")


# ── Main ──────────────────────────────────────────────────────────────────────

PDF_URL = "https://drive.google.com/file/d/10D0KefogRHFsWPlm7AYSwlLKL8xC8B8a/view?usp=sharing"


def main():
    header("StudyAI v2  –  Tvoj AI tutor s vedeckými technikami")
    print(f"{C.CYAN}  Skúška o 2 dni – používame: Active Recall, SM-2, Feynman, Interleaving!{C.END}\n")

    ai = StudyAI()

    # ── 1. Load topics ────────────────────────────────────────────────────────
    section("Krok 1 – Okruhy na skúšku")
    print(f"  PDF URL: {PDF_URL}\n")
    ans = input("  Načítam okruhy z PDF? (a/n) [a]: ").strip().lower()

    if ans != "n":
        ai.topics = ai.extract_topics_from_pdf(PDF_URL)
        if not ai.topics:
            err("PDF sa nepodarilo načítať. Zadaj témy manuálne.")
            ai.topics = ai.ask_manual_topics()
    else:
        ai.topics = ai.ask_manual_topics()

    if not ai.topics:
        err("Žiadne témy. Ukončujem.")
        sys.exit(1)

    ai.init_states()

    section("Načítané témy")
    for i, t in enumerate(ai.topics, 1):
        print(f"  {C.GREEN}{i:2}. {t}{C.END}")

    # ── 2. Find resources ─────────────────────────────────────────────────────
    section("Krok 2 – Hľadanie zdrojov")
    ans2 = input("  Hľadám vzdelávacie zdroje pre každú tému? (a/n) [a]: ").strip().lower()
    if ans2 != "n":
        ai.resources = ai.find_resources()
        ok(f"Zdroje nájdené pre {len(ai.resources)} tém.")
    else:
        ok("Preskočené – výučba bude bez externých zdrojov.")

    # ── 3. Tutoring ───────────────────────────────────────────────────────────
    section("Krok 3 – Interaktívna výučba s vedeckými technikami")
    print(f"""  {C.YEL}Techniky:{C.END}
    Active Recall    – najprv TY odpovedáš, potom vysvetlenie
    Spaced Repetition – slabšie témy sa opakujú častejšie
    Feynman          – vysvetlíš ty, tutor opravuje
    Interleaving     – mix tém pre lepšiu retenciu
    Elaboratívny výsluch – "Prečo?", "Čo by sa stalo ak...?"
    Dual Coding      – ASCII diagramy + text
    Chunking         – max 5 kľúčových bodov naraz
    Okamžitá spätná väzba – každá odpoveď hodnotená ihneď

  {C.YEL}Kľúčové príkazy:{C.END}
    kvíz, flash, feynman, recall, slabé, plán, konf [1-5], stav, exit
""")
    input("  Stlač Enter a začíname …")
    ai.tutoring_session()


if __name__ == "__main__":
    main()

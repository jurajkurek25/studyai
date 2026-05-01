#!/usr/bin/env python3
"""
StudyAI - AI Tutoring Application
Finds learning resources and teaches you exam material efficiently.
Exam in 2 days? Let's go!
"""

import os
import sys
import json
import re
import anthropic

# ── ANSI colors ──────────────────────────────────────────────────────────────

class C:
    BOLD  = "\033[1m"
    HEAD  = "\033[95m"
    BLUE  = "\033[94m"
    CYAN  = "\033[96m"
    GREEN = "\033[92m"
    YEL   = "\033[93m"
    RED   = "\033[91m"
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


# ── Helpers ───────────────────────────────────────────────────────────────────

def run_tool_loop(client: anthropic.Anthropic, model: str, messages: list, tools: list,
                  max_tokens: int = 4096, system: str = "") -> str:
    """
    Drive the tool-use loop (web_search / web_fetch) and return the final text.
    Handles arbitrarily many round-trips until stop_reason == 'end_turn'.
    """
    kwargs = dict(model=model, max_tokens=max_tokens, tools=tools, messages=messages)
    if system:
        kwargs["system"] = system

    full_text = ""
    while True:
        resp = client.messages.create(**kwargs)

        # Collect text blocks
        for block in resp.content:
            if block.type == "text":
                full_text += block.text

        if resp.stop_reason != "tool_use":
            break

        # Build tool results
        tool_results = []
        for block in resp.content:
            if block.type == "tool_use":
                # Server-side tools (web_search / web_fetch) are executed by
                # Anthropic's infrastructure – we just echo back a placeholder
                # so the loop can continue.  In practice the API resolves them.
                tool_results.append({
                    "type": "tool_result",
                    "tool_use_id": block.id,
                    "content": "(server-side tool result)",
                })

        # Append assistant turn + tool results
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
        # Use Sonnet for fast resource discovery, Opus for rich tutoring
        self.model_fast  = "claude-sonnet-4-6"
        self.model_tutor = "claude-opus-4-7"

        self.topics: list[str] = []
        self.resources: dict   = {}
        self.history: list     = []   # conversation history for tutoring

    # ── Step 1: topics ────────────────────────────────────────────────────────

    def extract_topics_from_pdf(self, pdf_url: str) -> list[str]:
        """Fetch the PDF via web_fetch and extract exam topics."""
        info(f"Fetching PDF: {pdf_url}")

        # Try to convert Google Drive share URL → direct download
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

    def ask_manual_topics(self) -> list[str]:
        """Fallback: let the user type topics line by line."""
        section("Zadaj témy manuálne")
        print("Zadam každú tému na nový riadok. Prázdny riadok = koniec.\n")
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

    # ── Step 2: resources ─────────────────────────────────────────────────────

    def find_resources(self) -> dict:
        """
        For each topic, search the web for learning material and return a
        structured dict with key_points, sources and a quick_summary.
        """
        resources = {}
        total = len(self.topics)
        for i, topic in enumerate(self.topics, 1):
            info(f"[{i}/{total}] Hľadám zdroje: {topic}")
            prompt = f"""Nájdi najlepšie vzdelávacie materiály pre tému: "{topic}"

Použi web_search a web_fetch.  Hľadaj:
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

            # Try to parse JSON; fall back to raw text snippet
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
        res_json = json.dumps(self.resources, ensure_ascii=False, indent=2)
        return f"""Si expertný AI tutor. Študent má skúšku O 2 DNI.

═══ TÉMY NA SKÚŠKU ═══
{topics_list}

═══ NÁJDENÉ ZDROJE & KĽÚČOVÉ BODY ═══
{res_json}

═══ TVOJA ÚLOHA ═══
• Vyučuj systematicky, téma po téme
• Každú tému vysvetli (jasne, stručne), daj príklad, potom urob MINI-KVÍZ (3 otázky)
• Oprav chyby jemne, pochváľ správne odpovede
• Odkazuj na konkrétne zdroje ktoré poznáš
• Používaj mnemotechniky, skratky, analógie
• Hovor po SLOVENSKY (alebo česky ak si to student praje)
• Buď povzbudzujúci – skúška je blízko, čas je vzácny!

═══ PRÍKAZY KTORÉ STUDENT MÔŽE PÍSAŤ ═══
kvíz      → spusti test z aktuálnej témy
ďalej     → nasledujúca téma
späť      → predchádzajúca téma
zopakuj   → rýchle zhrnutie aktuálnej témy
príklad   → ďalší príklad
zdroj     → ukáž zdroje a linky
stav      → koľko tém je hotových
pomoc     → zobraz tieto príkazy
exit      → ukonči reláciu"""

    def _stream_response(self, messages: list, system: str) -> str:
        """Stream a tutoring response and return full text."""
        print(f"\n{C.BOLD}{C.CYAN}Tutor:{C.END} ", end="", flush=True)
        full = ""
        try:
            with self.client.messages.stream(
                model=self.model_tutor,
                max_tokens=4096,
                system=system,
                thinking={"type": "adaptive"},
                messages=messages,
            ) as stream:
                for event in stream:
                    if event.type == "content_block_delta":
                        if event.delta.type == "text_delta":
                            print(event.delta.text, end="", flush=True)
                            full += event.delta.text
        except anthropic.BadRequestError as exc:
            # Adaptive thinking not supported in this context – retry without
            err(f"Streaming error: {exc}")
            resp = self.client.messages.create(
                model=self.model_tutor,
                max_tokens=4096,
                system=system,
                messages=messages,
            )
            for block in resp.content:
                if block.type == "text":
                    print(block.text, end="", flush=True)
                    full += block.text
        print()
        return full.strip()

    def tutoring_session(self):
        """Interactive tutoring loop."""
        header("StudyAI – Interaktívna výučba")
        system = self._build_system_prompt()

        # Kickoff message
        kick = "Ahoj! Predstav sa, povedz aké témy nás čakajú a začni s prvou témou."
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
                print(f"\n{C.GREEN}{C.BOLD}Hodne šťastia na skúške! Zvládneš to! 🍀{C.END}")
                break

            self.history.append({"role": "user", "content": user_in})
            reply = self._stream_response(self.history, system)
            if reply:
                self.history.append({"role": "assistant", "content": reply})

            # Trim history so we stay well under the context window
            # Keep the first exchange (context) + last 30 turns
            if len(self.history) > 34:
                self.history = self.history[:2] + self.history[-30:]


# ── Main ──────────────────────────────────────────────────────────────────────

PDF_URL = "https://drive.google.com/file/d/10D0KefogRHFsWPlm7AYSwlLKL8xC8B8a/view?usp=sharing"


def main():
    header("StudyAI  –  Tvoj AI tutor pre skúšky")
    print(f"{C.CYAN}  Skúška o 2 dni – začíname hneď!{C.END}\n")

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
    section("Krok 3 – Interaktívna výučba")
    print(f"""  {C.YEL}Príkazy:{C.END}
    kvíz    – test z aktuálnej témy
    ďalej   – nasledujúca téma
    zopakuj – zhrnutie
    zdroj   – zdroje a linky
    stav    – pokrok
    exit    – ukončiť
""")
    input("  Stlač Enter a začíname …")
    ai.tutoring_session()


if __name__ == "__main__":
    main()

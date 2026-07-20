# DecodeLabs Industrial Training Kit: Project 1 - Rule-Based AI Chatbot

A deterministic, rule-based tech-support assistant implemented in Python. 

## Architectural Philosophy: The Logic Engine
As defined in the project specification, before managing the probabilistic nature of a Large Language Model (LLM), we must master the deterministic precision of a Logic Engine. This project is built as a "white box" where control flow is explicit and 100% predictable.

### Algorithmic Efficiency vs. Technical Debt
- **The Anti-Pattern (Avoided)**: We avoid using an `if-elif` ladder for intent matching. An `if-elif` structure grows linearly ($O(N)$ complexity) and results in high technical debt, structural weakness, and cascading logic failures.
- **The Solution (Implemented)**: We leverage a **Hash Map / Python Dictionary** to map sanitized inputs to predefined responses in constant time ($O(1)$ complexity) using the atomic `.get()` method.

---

## Features
1. **Infinite Input Loop**: Runs continuously in a `while` loop until an exit command is received.
2. **Robust Sanitization**: Handles casing differences and trailing/leading whitespaces (e.g., `  HeLLo  ` correctly maps to `hello`).
3. **Structured Knowledge Base**: Contains 5+ core tech support intents including greetings, hours, services, pricing, and contact details.
4. **Fallback Handling**: Gracefully defaults to a helpful message when input is unrecognized.
5. **Keyword Search Fallback**: If an exact match fails, checks for keyword substrings (e.g., "what are your hours?" contains "hours" and maps to hours).
6. **Graceful Exit**: Cleanly intercepts `exit`, `quit`, `bye`, or `stop` to terminate the program.

---

## Getting Started

### Prerequisites
- Python 3.x installed.

### File Structure
- [chatbot.py](file:///d:/Work/Internship_decodelabs/P1/chatbot.py): Core logic, knowledge base, and interactive shell loop.
- [test_chatbot.py](file:///d:/Work/Internship_decodelabs/P1/test_chatbot.py): Automated test suite verifying sanitization, direct/fallback lookups, and exit triggers.

---

## Running the Chatbot
To start the chatbot and interact with it via the CLI:
```bash
python chatbot.py
```

### Example Interaction
```text
==================================================
      DecodeLabs Rule-Based Tech Support Bot      
==================================================
Type your questions below. Type 'exit' to quit.
--------------------------------------------------
You: Hello
Bot: Hello! Welcome to DecodeLabs Tech Support. How can I help you today?

You:   hours
Bot: Our support center is open Monday through Friday, 9:00 AM to 6:00 PM IST.

You: pricing
Bot: Our support plans start from $49/month for Basic tier up to $299/month for Enterprise tier.

You: invalid-query
Bot: I'm sorry, I don't quite understand that query. Please try asking about our 'hours', 'services', 'pricing', or 'contact' information.

You: bye
Bot: Goodbye! Thank you for contacting DecodeLabs.
```

---

## Running the Tests
To execute the automated unit test suite and verify code correctness:
```bash
python -m unittest test_chatbot.py
```
All tests should run and output `OK`.

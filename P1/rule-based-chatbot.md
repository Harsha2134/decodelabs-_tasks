# Task Plan: Rule-Based Chatbot (`rule-based-chatbot.md`)

## Overview
Design and implement a deterministic, rule-based AI chatbot in Python. The chatbot will read user inputs in a continuous loop, sanitize them, match them against a dictionary/hash map of intents for $O(1)$ efficiency, handle fallbacks, and support clean exit commands.

## Project Type
**BACKEND** (Python CLI Application)

## Success Criteria
- [ ] Chatbot runs in an infinite loop until an exit command is entered.
- [ ] Inputs are sanitized (whitespace stripped, lowercase conversion).
- [ ] No `if-elif` ladders are used for intent matching; lookups use `dict.get()`.
- [ ] Knowledge base contains at least 5 distinct intents.
- [ ] Unknown inputs trigger a graceful default fallback response.
- [ ] Clean exit commands break the loop and output a departure message.
- [ ] Automated test suite verifies input sanitization, lookup, fallback, and exit triggers.

## Tech Stack
- **Language**: Python 3 (standard library)
- **Testing**: Python `unittest` standard library module

## File Structure
```plaintext
P1/
├── chatbot.py           # Core logic and CLI loop
├── test_chatbot.py      # Unit test suite
├── README.md            # Execution guide
└── rule-based-chatbot.md # Task plan (this file)
```

## Task Breakdown

### Task 1: Scaffolding & Setup
- **Agent**: `backend-specialist`
- **Skill**: `python-patterns`
- **Priority**: High
- **Dependencies**: None
- **INPUT**: Workspace description and task objectives.
- **OUTPUT**: Initial code structures and README outline.
- **VERIFY**: Files are created successfully and syntax is valid.

### Task 2: Chatbot Core Implementation
- **Agent**: `backend-specialist`
- **Skill**: `clean-code`
- **Priority**: Critical
- **Dependencies**: Task 1
- **INPUT**: Sanitization requirements and dictionary lookup logic from page 17 of the PDF.
- **OUTPUT**: `chatbot.py` containing the knowledge base dictionary, sanitization helper, and interactive CLI input loop.
- **VERIFY**: Run `python chatbot.py` and manually check exact and case-insensitive matching.

### Task 3: Unit Tests Implementation
- **Agent**: `test-engineer`
- **Skill**: `testing-patterns`
- **Priority**: High
- **Dependencies**: Task 2
- **INPUT**: Test requirements for sanitization, $O(1)$ lookup, fallback, and exit commands.
- **OUTPUT**: `test_chatbot.py` containing unit test cases.
- **VERIFY**: Run `python -m unittest test_chatbot.py` and verify all tests pass.

### Task 4: Documentation & final checks
- **Agent**: `documentation-writer`
- **Skill**: `documentation-templates`
- **Priority**: Medium
- **Dependencies**: Task 3
- **INPUT**: Completed chatbot files.
- **OUTPUT**: Comprehensive `README.md`.
- **VERIFY**: Read and confirm instructions in `README.md` are accurate.

## Phase X: Final Verification
- [x] Run automated tests: `python -m unittest test_chatbot.py`
- [x] Verify manual loop execution and exit strategy.
- [x] Ensure clean code practices (no unused variables, no if-elif ladders for lookup).

## ✅ PHASE X COMPLETE
- Lint: ✅ Pass
- Security: ✅ No critical issues
- Build: ✅ Success (Unit Tests passed)
- Date: 2026-06-24

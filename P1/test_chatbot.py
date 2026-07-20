"""
Unit tests for DecodeLabs Rule-Based AI Chatbot
"""

import unittest
from chatbot import sanitize_input, get_chatbot_response, RESPONSES, EXIT_COMMANDS, DEFAULT_FALLBACK

class TestChatbotLogic(unittest.TestCase):
    
    def test_sanitize_input(self):
        """Verify that whitespace is stripped and input is downcased."""
        self.assertEqual(sanitize_input("  HELLO  "), "hello")
        self.assertEqual(sanitize_input("hOuRs"), "hours")
        self.assertEqual(sanitize_input("  pricing"), "pricing")
        self.assertEqual(sanitize_input(""), "")
        self.assertEqual(sanitize_input(None), "")
        
    def test_exact_lookup(self):
        """Verify O(1) exact intent lookup works for standard queries."""
        self.assertEqual(get_chatbot_response("hours"), RESPONSES["hours"])
        self.assertEqual(get_chatbot_response("services"), RESPONSES["services"])
        self.assertEqual(get_chatbot_response("pricing"), RESPONSES["pricing"])
        
    def test_case_insensitive_and_whitespace_lookup(self):
        """Verify lookup works after input sanitization."""
        # Standard workflow: sanitize first, then look up
        input_raw = "  CoSt  "
        clean = sanitize_input(input_raw)
        self.assertEqual(clean, "cost")
        self.assertEqual(get_chatbot_response(clean), RESPONSES["cost"])
        
    def test_keyword_fallback(self):
        """Verify that if exact lookup fails, keyword detection fires."""
        # "tell me about your pricing options" is not in the dictionary keys,
        # but contains the keyword "pricing" which should map to the pricing response.
        self.assertEqual(get_chatbot_response("tell me about your pricing options"), RESPONSES["pricing"])
        self.assertEqual(get_chatbot_response("how do I contact you guys?"), RESPONSES["contact"])
        
    def test_default_fallback(self):
        """Verify that completely unknown inputs return the default fallback."""
        self.assertEqual(get_chatbot_response("random gibberish question"), DEFAULT_FALLBACK)
        self.assertEqual(get_chatbot_response("sky is blue"), DEFAULT_FALLBACK)
        
    def test_exit_commands(self):
        """Verify exit commands are correctly classified."""
        for cmd in EXIT_COMMANDS:
            self.assertIn(cmd, EXIT_COMMANDS)
        self.assertTrue(sanitize_input("  EXIT  ") in EXIT_COMMANDS)
        self.assertTrue(sanitize_input("bye") in EXIT_COMMANDS)

if __name__ == "__main__":
    unittest.main()

"""
DecodeLabs Industrial Training Kit
Project 1: Rule-Based AI Chatbot
"""

import sys

# Define knowledge base dictionary mapping user intents to responses
RESPONSES = {
    "hello": "Hello! Welcome to DecodeLabs Tech Support. How can I help you today?",
    "hi": "Hi there! Welcome to DecodeLabs Tech Support. How can I help you today?",
    "hey": "Hey! Welcome to DecodeLabs Tech Support. How can I help you today?",
    "greetings": "Greetings! Welcome to DecodeLabs Tech Support. How can I help you today?",
    
    "hours": "Our support center is open Monday through Friday, 9:00 AM to 6:00 PM IST.",
    "open": "Our support center is open Monday through Friday, 9:00 AM to 6:00 PM IST.",
    "timing": "Our support center is open Monday through Friday, 9:00 AM to 6:00 PM IST.",
    
    "services": "We offer general IT support, software troubleshooting, cloud consulting, and network setup services.",
    "offers": "We offer general IT support, software troubleshooting, cloud consulting, and network setup services.",
    "support": "We offer general IT support, software troubleshooting, cloud consulting, and network setup services.",
    
    "contact": "You can contact our support team via email at support@decodelabs.tech or call us at +91 89330 06408.",
    "email": "You can contact our support team via email at support@decodelabs.tech or call us at +91 89330 06408.",
    "phone": "You can contact our support team via email at support@decodelabs.tech or call us at +91 89330 06408.",
    
    "pricing": "Our support plans start from $49/month for Basic tier up to $299/month for Enterprise tier.",
    "cost": "Our support plans start from $49/month for Basic tier up to $299/month for Enterprise tier.",
    "price": "Our support plans start from $49/month for Basic tier up to $299/month for Enterprise tier.",
}

# Predefined commands to cleanly exit the loop
EXIT_COMMANDS = {"exit", "quit", "bye", "stop"}

# Fallback response when no intents match
DEFAULT_FALLBACK = "I'm sorry, I don't quite understand that query. Please try asking about our 'hours', 'services', 'pricing', or 'contact' information."

def sanitize_input(user_input: str) -> str:
    """Strip leading/trailing whitespace and convert to lowercase."""
    if user_input is None:
        return ""
    return user_input.lower().strip()

def get_chatbot_response(clean_input: str) -> str:
    """
    Retrieve chatbot response using O(1) dictionary lookup.
    Falls back to a keyword-matching logic if exact match is not found.
    """
    # 1. Try exact match (O(1))
    response = RESPONSES.get(clean_input)
    if response:
        return response
    
    # 2. Try simple keyword detection as a fallback (O(N) where N is number of keys)
    for key, val in RESPONSES.items():
        if key in clean_input:
            return val
            
    # 3. Final default fallback
    return DEFAULT_FALLBACK

def main():
    print("==================================================")
    print("      DecodeLabs Rule-Based Tech Support Bot      ")
    print("==================================================")
    print("Type your questions below. Type 'exit' to quit.")
    print("--------------------------------------------------")
    
    while True:
        try:
            raw_input = input("You: ")
        except (KeyboardInterrupt, EOFError):
            print("\nBot: Goodbye! Thank you for contacting DecodeLabs.")
            break
            
        clean_input = sanitize_input(raw_input)
        
        # Check exit strategy
        if clean_input in EXIT_COMMANDS:
            print("Bot: Goodbye! Thank you for contacting DecodeLabs.")
            break
            
        # Get response
        reply = get_chatbot_response(clean_input)
        print(f"Bot: {reply}")

if __name__ == "__main__":
    main()

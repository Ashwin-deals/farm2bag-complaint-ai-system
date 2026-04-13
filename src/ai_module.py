try:
    from src.model import predict, rule_based_override
except ModuleNotFoundError:
    from model import predict, rule_based_override

import re
import os
import difflib

# Use a highly curated list of valid words rather than learning from noisy data
domain_words = {
    'app', 'wifi', 'login', 'promo', 'cart', 'otp', 'sms', 'ui', 'ux', 'checkout', 'refund', 'dlvr',
    'delivery', 'password', 'support', 'charged', 'payment', 'money', 'deducted', 'coupon', 'discount', 
    'code', 'billed', 'balance', 'credit', 'received', 'late', 'delay', 'missing', 'person', 'address',
    'time', 'arrived', 'marked', 'courier', 'driver', 'tracking', 'doorstep', 'package', 'box', 'wrong',
    'item', 'product', 'brand', 'incorrect', 'damaged', 'spoiled', 'expired', 'expiry', 'leaking', 'crushed',
    'stale', 'broken', 'quality', 'smell', 'less', 'quantity', 'grams', 'half', 'order', 'size', 'color',
    'taste', 'food', 'vegetables', 'milk', 'pizza', 'sandwich', 'groceries', 'carton', 'crash', 'crashed',
    'opening', 'error', 'logs', 'logging', 'session', 'expires', 'disconnect', 'battery', 'freezes', 'bug', 'server',
    'account', 'fix', 'please', 'help', 'page', 'issue', 'problem', 'customer', 'team', 'response', 'replying',
    'worst', 'terrible', 'unacceptable', 'angry', 'frustrated',
    'horrible', 'disgusting', 'pathetic', 'awful', 'trash', 'garbage', 'useless', 'ridiculous', 'upset', 'mad', 
    'furious', 'ruined', 'hate', 'scam', 'fraud', 'stealing', 'thieves', 'sucks', 'bullshit', 'wtf', 'disappointed', 
    'unprofessional', 'refuse',
    'receive', 'deliver', 'delivered', 'delivering', 'ordered', 'pending', 'cash', 'app', 'times', 'changed', 'ever', 'items', 'change',
    'never', 'every', 'refused', 'made', 'charger', 'cable', 'mad', 'street', 'walk', 'medicine', 'bottle', 'seal', 'results', 'search',
    'bar', 'card', 'manager', 'helpline', 'hangs', 'service', 'trash', 'squishy', 'bananas', 'black', 'rider', 'callback', 'fit'
}
valid_words_list = list(domain_words)

def correct_spelling(text):
    words = re.findall(r'\b[a-zA-Z]+\b', text)
    
    corrected_text = text
    for word in words:
        if len(word) >= 2 and word.lower() not in domain_words:
            matches = difflib.get_close_matches(word.lower(), valid_words_list, n=1, cutoff=0.90)
            if matches:
                correction = matches[0]
                pattern = r'\b' + re.escape(word) + r'\b'
                corrected_text = re.sub(pattern, correction, corrected_text, count=1, flags=re.IGNORECASE)
                
    return corrected_text

def detect_sentiment(text):
    angry_keywords = [
        "worst", "terrible", "unacceptable", "angry", "frustrated", "horrible", "disgusting", "pathetic",
        "awful", "trash", "garbage", "useless", "ridiculous", "upset", "mad", "furious", "ruined", "hate",
        "scam", "fraud", "stealing", "thieves", "sucks", "bullshit", "wtf", "disappointed", "unprofessional", "refuse"
    ]
    text_lower = text.lower()
    for keyword in angry_keywords:
        if keyword in text_lower:
            return "ANGRY"
    return "NORMAL"

def process_complaint(text):
    corrected_text = correct_spelling(text)
    rule_category = rule_based_override(corrected_text)

    if rule_category:
        category = rule_category
        confidence = 0.9
    else:
        category, confidence = predict(corrected_text)
        category = str(category)
        
        # Optional fallback for unsure ML predictions
        if confidence < 0.25:
            category = "REVIEW"

    sentiment = detect_sentiment(corrected_text)

    if sentiment == "ANGRY":
        assigned_to = "RM"
    elif category in ["DELIVERY", "PRODUCT"]:
        assigned_to = "HUB"
    elif category == "TECHNICAL":
        assigned_to = "DEVELOPERS"
    else:
        assigned_to = "RM"

    return {
        "summary": corrected_text[:60],
        "category": category,
        "priority": "CRITICAL" if sentiment == "ANGRY" else "NORMAL",
        "assigned_to": assigned_to,
        "confidence": round(float(confidence), 2),
        "sentiment": sentiment,
        "corrected_text": corrected_text
    }

if __name__ == "__main__":
    import json
    import os

    # Get correct paths relative to root
    base_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    complaint_file = os.path.join(base_dir, "data", "complaint.txt")
    results_file = os.path.join(base_dir, "data", "results.json")

    # Read complaints
    with open(complaint_file, "r") as f:
        complaints = [line.strip() for line in f if line.strip()]

    results = []
    for c in complaints:
        results.append(process_complaint(c))

    # Write to results.json
    with open(results_file, "w") as f:
        json.dump(results, f, indent=4)

    print(f"Successfully processed {len(complaints)} complaints and saved to data/results.json")

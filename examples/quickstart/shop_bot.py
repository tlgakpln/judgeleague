"""A stand-in for your app: a shop's support bot with canned answers, so no API key is needed.

Set BOT_CHANGE to imitate a new release: "friendly" is a small rewording, "concise" keeps only
the first sentence of every answer.
"""

import os

ANSWERS = {
    "How long do I have to return an item?": "You have 30 days from delivery to return it.",
    "Is standard shipping free?": "Standard shipping is free on orders over 40 euros.",
    "How fast is express delivery?": "Express orders arrive in 1-2 business days.",
    "Which cards do you accept?": "We accept Visa, Mastercard and American Express.",
    "Can I pay with PayPal?": "Yes, PayPal works at checkout.",
    "How long is the warranty?": "All electronics have a 2-year warranty.",
    "When is support open?": "Our team is available Monday to Friday, 9:00-17:00.",
    "How do I reset my password?": "Use the 'Forgot password' link on the sign-in page.",
    "Do you ship to Norway?": "Yes, we ship to Norway and Switzerland.",
    "Can I change my order?": "Changes are possible within 1 hour of ordering.",
    "How do I track my parcel?": "A tracking link is in your shipping email.",
    "Do you sell gift cards?": "Yes. Gift cards start at 10 euros.",
    "When will I get my refund?": "We refund once the parcel is back. It takes 5 business days.",
    "What if my item arrives broken?": "Sorry about that. Send us a photo within 7 days.",
    "Can I collect my order?": "Yes. Pick it up at our Berlin store.",
    "Is there a student discount?": "There is. Students get 10% off.",
    "How do I cancel a subscription?": "No problem. Open Account and choose Cancel plan.",
    "Can I return sale items?": "You can. Sale items get store credit only.",
    "Do you price match?": "We do. Send us the link within 14 days.",
    "How do I get an invoice?": "Easy. Download it from Order history.",
    "Can I order by phone?": "Sorry, we do not. Orders are online only.",
    "What does express shipping cost?": "There is one flat fee. Express is 9 euros.",
    "How long are items held in the cart?": "Not forever. A cart is kept for 3 days.",
    "Can I ship to a parcel locker?": "Yes, you can. Choose 'Locker' at checkout.",
    "Do you recycle old devices?": "Yes. Bring them to the Berlin store.",
    "Can I use two discount codes?": "No, one code per order.",
    "Do you wrap gifts?": "Yes, gift wrapping costs 3 euros.",
    "What is the minimum order?": "There is no minimum order.",
    "Where are you based?": "Please see our website.",
    "Do you have a loyalty programme?": "I am not sure.",
}

# A "friendlier" release: warmer wording that loses two facts and adds one.
FRIENDLY = {
    "How long do I have to return an item?": "Take your time: you have a whole month!",
    "Is standard shipping free?": "Good news: big orders ship at no charge!",
    "Where are you based?": "Come and say hi, we are based in Berlin!",
}


def answer(case) -> str:
    """The app under test: a TestCase goes in, the answer comes out."""
    text = ANSWERS[case.input]
    change = os.environ.get("BOT_CHANGE", "")
    if change == "friendly":
        return FRIENDLY.get(case.input, text)
    if change == "concise":
        return text.split(". ")[0]
    return text

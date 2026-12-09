"""Varied, realistic ticket text built from templates with slots.

Each ticket gets: a topic, one of several subject lines for that topic, and a body built from
an optional greeting + 1-2 topic sentences + an optional context sentence + a closing + a sign-off.
Slots like {n} or {feature} are filled with random values, so even the same topic reads differently.
Everything is drawn from the seeded rng, so the same seed still gives exactly the same text.

Priority depends on the topic (outages are more often urgent than demo requests), like real data.
"""

import random

WEEKDAYS = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday"]
FEATURES = ["reporting", "dashboard", "user management", "billing page", "search", "audit log", "scheduler"]
INTEGRATIONS = ["Salesforce", "HubSpot", "Slack", "Zendesk", "Jira", "Google Sheets"]
CONTACT_FIRST_NAMES = ["Alex", "Sam", "Jordan", "Taylor", "Morgan", "Casey", "Riley", "Jamie", "Avery", "Drew"]

# Priority weights in the order (low, medium, high, urgent).
TOPICS = {
    "login": {
        "priority": [5, 20, 45, 30],
        "subjects": ["Cannot log in", "Login broken for our team", "Users locked out", "Invalid session error on login"],
        "details": [
            "Since {weekday}, {n} of our users get an 'invalid session' error when they try to log in.",
            "Nobody on our team can sign in this morning; the page just reloads after entering the password.",
            "Login works on mobile but fails in the browser for about {n} people here.",
        ],
    },
    "billing": {
        "priority": [15, 50, 30, 5],
        "subjects": ["Invoice amount looks wrong", "Charged twice this month", "Billing question", "Unexpected charge"],
        "details": [
            "Our latest invoice is ${amount} higher than our plan price.",
            "It looks like we were charged twice on {weekday} for the same subscription.",
            "The invoice lists {n_more} seats, but we only have {n} active users.",
        ],
    },
    "export": {
        "priority": [20, 45, 30, 5],
        "subjects": ["Export to CSV fails", "Report export stuck", "Cannot download report"],
        "details": [
            "The CSV export spins forever and never downloads for reports over {n} rows.",
            "Exports from the {feature} have been failing since {weekday} with no error message.",
            "When we export, the file is empty except for the header row.",
        ],
    },
    "seats": {
        "priority": [35, 50, 15, 0],
        "subjects": ["Need to add more seats", "Seat increase request", "Adding new team members"],
        "details": [
            "We hired new people and need {n} more seats on our plan.",
            "Can you raise our seat limit from {n} to {n_more}? We are onboarding a new team.",
            "We are trying to invite {n} new users but get a 'seat limit reached' message.",
        ],
    },
    "performance": {
        "priority": [10, 40, 40, 10],
        "subjects": ["Dashboard is very slow", "Pages loading slowly", "Performance problems"],
        "details": [
            "The {feature} takes over a minute to load for us.",
            "Since {weekday}, every page in the app is noticeably slower than usual.",
            "Our users report that the {feature} times out about half the time.",
        ],
    },
    "api_errors": {
        "priority": [0, 15, 45, 40],
        "subjects": ["API returns 500 errors", "API failures in production", "Intermittent API errors"],
        "details": [
            "Roughly one in {n} API calls returns a 500 error since the last release.",
            "Our production job that calls your API started failing on {weekday}.",
            "We see timeouts and 502 responses from the API several times an hour.",
        ],
    },
    "password_reset": {
        "priority": [10, 40, 40, 10],
        "subjects": ["Password reset email not arriving", "No reset email received", "Cannot reset password"],
        "details": [
            "Reset emails are not reaching our inbox, including the spam folder.",
            "{n} of our users requested a password reset on {weekday} and none got the email.",
            "The reset link in the email says it has expired as soon as we click it.",
        ],
    },
    "data_retention": {
        "priority": [60, 35, 5, 0],
        "subjects": ["Question about data retention", "How long is data stored?", "Data deletion policy"],
        "details": [
            "How long do you keep deleted records, and can we shorten that period?",
            "Our compliance team needs to know where our data is stored and for how long.",
            "If we delete a user, is their data removed from backups after {n} days?",
        ],
    },
    "integration": {
        "priority": [5, 30, 45, 20],
        "subjects": ["Integration stopped syncing", "{integration} sync broken", "Data not syncing"],
        "details": [
            "Our {integration} integration has not synced any records since {weekday}.",
            "About {n} records are missing in {integration} after the last sync.",
            "The {integration} connection shows as active, but nothing new comes through.",
        ],
    },
    "demo": {
        "priority": [65, 30, 5, 0],
        "subjects": ["Request for a product demo", "Walkthrough for new manager", "Training session request"],
        "details": [
            "Our new manager would like a walkthrough of the {feature}.",
            "Could someone show our team how to get more out of the {feature}?",
            "We have {n} new users who would benefit from a short training session.",
        ],
    },
    "timezone": {
        "priority": [35, 50, 15, 0],
        "subjects": ["Wrong timezone on reports", "Report times are off", "Timezone setting ignored"],
        "details": [
            "Scheduled reports arrive with timestamps in the wrong timezone.",
            "All times in the {feature} are shifted by {n2} hours.",
            "We changed our timezone setting on {weekday}, but reports still use the old one.",
        ],
    },
    "cancel_addon": {
        "priority": [50, 45, 5, 0],
        "subjects": ["Cancel add-on", "Remove add-on from subscription", "Downgrade request"],
        "details": [
            "Please remove the analytics add-on from our subscription.",
            "We no longer use the {feature} add-on and would like to cancel it before the next invoice.",
            "Can you downgrade us and remove the extra add-ons from our plan?",
        ],
    },
}

GREETINGS = ["Hi team,", "Hello,", "Hi there,", "Good morning,", ""]
CONTEXT_SENTENCES = [
    "We are on the {tier} plan.",
    "This is affecting our day-to-day work.",
    "We already tried clearing the cache and using a different browser.",
    "Nothing changed on our side as far as we know.",
    "A colleague raised something similar a while ago.",
    "",
]
CLOSINGS = [
    "Can you take a look?",
    "Please let us know what to do next.",
    "Any help would be appreciated.",
    "Thanks in advance.",
    "Let me know if you need more details.",
]


def make_ticket_text(rng: random.Random, company: str, tier: str) -> tuple[str, str, str]:
    """Return (subject, body, priority) for one ticket from the given company."""
    topic = TOPICS[rng.choice(sorted(TOPICS))]  # sorted so the order never depends on dict internals
    slots = {
        "n": rng.randint(3, 40),
        "n2": rng.randint(2, 9),
        "amount": rng.choice([49, 120, 250, 480, 900]),
        "weekday": rng.choice(WEEKDAYS),
        "feature": rng.choice(FEATURES),
        "integration": rng.choice(INTEGRATIONS),
        "tier": tier,
    }
    slots["n_more"] = slots["n"] + slots["n2"]  # always larger than n, for "from {n} to {n_more}" sentences

    subject = rng.choice(topic["subjects"]).format(**slots)
    details = rng.sample(topic["details"], k=rng.randint(1, 2))
    greeting = rng.choice(GREETINGS)
    sentences = [
        *(d.format(**slots) for d in details),
        rng.choice(CONTEXT_SENTENCES).format(**slots),
        rng.choice(CLOSINGS),
    ]
    signoff = f"{rng.choice(CONTACT_FIRST_NAMES)}, {company}"
    lines = [greeting, " ".join(s for s in sentences if s), signoff]
    body = "\n".join(line for line in lines if line)
    priority = rng.choices(["low", "medium", "high", "urgent"], weights=topic["priority"])[0]
    return subject, body, priority

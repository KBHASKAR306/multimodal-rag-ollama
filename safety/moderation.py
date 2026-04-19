# safety/moderation.py
from common import client

def moderate(text):

    result = client.moderations.create(
        model="omni-moderation-latest",
        input=text
    )

    return result.results[0].flagged

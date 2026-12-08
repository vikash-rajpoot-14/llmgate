"""HTTP application package.

``app.create_app`` builds the ASGI app. ``routes`` is the OpenAI, health,
and admin surface. ``middleware`` stamps the request id that the rest of
the pipeline logs.
"""

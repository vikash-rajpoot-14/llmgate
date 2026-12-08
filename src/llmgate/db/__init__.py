"""Database models and session helpers.

Postgres holds keys and the usage ledger. The request path opens a short
session for auth and another for the usage insert. It does not keep a
session across the provider call.
"""

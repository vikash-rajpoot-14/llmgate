"""Virtual keys, rate limits, and budgets.

``GatewayService._authorize`` uses keys and budget. ``_limit`` uses the
token bucket. ``_finish`` writes usage and charges the budget after a
provider call.
"""

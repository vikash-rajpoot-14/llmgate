"""PII redaction and prompt-injection checks.

Both run inside ``GatewayService.chat`` after auth and before the provider.
Injection sees original text. Redaction runs on a copy.
"""

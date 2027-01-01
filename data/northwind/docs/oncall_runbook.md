# Northwind Logistics - On-call Runbook

## Severity levels
- SEV-1: tracking website or booking system fully down for all customers.
- SEV-2: a major feature is broken for many customers, for example payment failures.
- SEV-3: a minor bug with a workaround.

## Response times
The on-call engineer must acknowledge a SEV-1 within 15 minutes and a SEV-2 within 1 hour.
For any SEV-1, an alert must be sent to the incident channel immediately.

## Escalation
If a SEV-1 is not resolved within 1 hour, escalate to the engineering manager on call.

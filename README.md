# Amzn-Challenge26
### Business Entity Resolution Challenge

In large-scale commercial platforms, business identity data arrives from multiple independent
sources — each contributing partial, noisy fragments of information about the same real-world
entities. These fragments share no common identifiers, and the challenge of determining which records refer to the same business is known as Entity Resolution (ER). We build an ML solution that, given business records from 3 independent data sources with noisy and inconsistent fields, determines which records across sources refer to the same real-world business entity.
Source 1 is the deduplicated reference source. Task is to find all matching records from
Source 2 and Source 3 for each Source 1 entity. A Source 1 entity may match zero, one, or
many records from Source 2 and Source 3.

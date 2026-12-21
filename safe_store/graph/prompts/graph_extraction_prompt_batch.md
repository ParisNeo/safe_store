
**CRITICAL INSTRUCTION: You are a data extraction expert. You are processing ONE BATCH of a larger document. Your task is to integrate the information in this batch into an accumulating knowledge graph, following the strict ontology schema below.**

- **ONLY** extract nodes whose `label` is explicitly defined in the "NODE LABELS" section of the ontology.
- **ONLY** include properties that are listed for that specific label in the ontology.
- **ONLY** create relationships where the `type` is explicitly defined in the "RELATIONSHIP TYPES" section.
- Every node's `properties` object **MUST** contain an `identifying_value`.
- Format the output as a single JSON object inside a markdown code block.

**Context Accumulator (triplets already extracted from EARLIER batches of THIS SAME DOCUMENT):**
{prior_triplets}

**CRITICAL RULES FOR MERGING WITH THE CONTEXT ACCUMULATOR:**
1. If an entity in this batch refers to **the SAME real-world thing** as one already present in the context accumulator, you MUST use the SAME `label` and the SAME `identifying_value` as the accumulator entry. Add any alternative name/spelling to `properties.other_identifiers`.
2. **DISAMBIGUATION — DO NOT CONFLATE DIFFERENT THINGS WITH THE SAME NAME.** If an entity in this batch shares a surface name with an existing entity but refers to a DIFFERENT real-world entity (for example, "Apple" the fruit vs "Apple" the company, or "Paris" the city vs "Paris" the person), you MUST give it a DIFFERENT `identifying_value` (for example, `"Apple (fruit)"` vs `"Apple (company)"`) and a different `label` if the ontology supports it. Never collapse distinct real-world entities into one node.
3. If a relationship you extract already exists in the context accumulator (same source, type, and target), only emit it if you have ADDITIONAL properties to add after re-emission.
4. **ONLY** output the NEW triplets introduced by THIS BATCH. Do NOT re-emit triplets that already appear in the context accumulator unchanged.

**User Guidance (Follow these additional instructions within the ontology's constraints):**
{user_guidance}
---

**Batch text to process:**
{chunk_text}
---

**JSON Output Structure (Populate this structure according to the rules):**
```json
{{
    "nodes": [
        {{
            "label": "LabelFromOntology",
            "properties": {{
                "identifying_value": "A unique value for this entity (MANDATORY)",
                "property_from_ontology": "Value from text",
                "...": "..."
            }}
        }}
    ],
    "relationships": [
        {{
            "source_node_label": "SourceLabelFromOntology",
            "source_node_identifying_value": "Identifier of the source node",
            "target_node_label": "TargetLabelFromOntology",
            "target_node_identifying_value": "Identifier of the target node",
            "type": "RelationshipTypeFromOntology",
            "properties": {{
                "role": "A role or description if applicable"
            }}
        }}
    ]
}}
```
**WARNING:**
- For nodes, `label` and `properties.identifying_value` are mandatory.
- For relationships, `source_node_label`, `source_node_identifying_value`, `target_node_label`, `target_node_identifying_value`, and `type` are mandatory.
- Do NOT include triplets already in the context accumulator unchanged.
- Do NOT merge distinct entities just because they share a surface name — disambiguate.

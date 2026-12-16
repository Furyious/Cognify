-- Export only for an authorized research operator.
-- Keep this CSV private; attempt_id is a pseudonymous join key.
select
  attempt_id::text,
  item_family_id,
  item_template_id,
  item_variant_id,
  is_correct,
  response_time_ms,
  adaptive_context_theta
from public.cognify_research_responses
where scoring_version = 'cognify-72-v3'
order by attempt_id, item_order;

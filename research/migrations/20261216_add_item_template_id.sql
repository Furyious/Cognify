-- Adds an explicitly versioned generator-template identifier for research diagnostics.
-- Nullable for backward compatibility with already deployed clients and historical rows.
alter table public.cognify_research_responses
  add column if not exists item_template_id text;

alter table public.cognify_research_responses
  drop constraint if exists cognify_research_responses_item_template_id_format_check;

alter table public.cognify_research_responses
  add constraint cognify_research_responses_item_template_id_format_check
  check (
    item_template_id is null
    or item_template_id ~ '^p[1-9][0-9]?_[a-z0-9_]+_v1$'
  );

comment on column public.cognify_research_responses.item_template_id is
  'Versioned generator-template classification; exploratory grouping only, not evidence of item equivalence.';

alter table public.cognify_research_responses
  drop constraint if exists cognify_research_responses_item_template_family_check;

alter table public.cognify_research_responses
  add constraint cognify_research_responses_item_template_family_check
  check (
    item_template_id is null
    or split_part(item_template_id, '_', 1) = item_family_id
  );

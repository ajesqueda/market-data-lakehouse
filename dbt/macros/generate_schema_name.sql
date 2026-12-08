{#- Use the folder's schema name as-is (silver, gold) instead of main_silver, main_gold. -#}
{% macro generate_schema_name(custom_schema_name, node) -%}
  {{ custom_schema_name | trim if custom_schema_name else target.schema }}
{%- endmacro %}

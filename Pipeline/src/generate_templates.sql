load spatial;

-- total_patch_area macro is defined in `init_db.sql`

create
or replace macro enquote (txt, start_quote := '"', end_quote := '"') as (start_quote || txt || end_quote);

create
or replace macro join_strings (strings, sep := ', ', final_sep := ' and ') as (
  select
    case
      when (strings).length () = 0 then null
      when (strings).length () = 1 then (strings[1]::text)
      else (strings[:-2]).array_to_string (sep) || final_sep || strings[-1]::text
    end
);

create or replace macro render_area_sqm (area_in_sqm) as ( 
    '~' || printf('%''d', (area_in_sqm).round(-3)::int) ||  ' sqm'
);

-- total_patch_area_macro is defined in `init_db.sql`
-- round to the closest 1000 sqm
create or replace macro render_primary_class (class, area_in_sqm) as ( 
  (class::text).enquote() || ' (' || render_area_sqm(area_in_sqm) ||')'
);

-- I am using the same rendering logic for primary and secondary
create or replace macro render_secondary_class (class, area_in_sqm) as ( 
  render_primary_class(class, area_in_sqm)
);

-- decided to drop the area_in_sqm information for tiny classes
create or replace macro render_marginal_class (class) as (
  (class::text).enquote()
);

create or replace macro primary_relative_threshold () as (0.25);
create or replace macro marginal_relative_threshold () as (0.05);

create or replace temporary table formatted_class_area_data (
  patch_id text primary key,
  num_classes int,
  primary_classes text[] not null,
  secondary_classes text[] not null,
  marginal_classes text[] not null,
);

insert into formatted_class_area_data by name (
  select patch_id,
    count(distinct lbl_19) as num_classes, -- although this should already be distinct per label
    coalesce(
      list((lbl_19).render_primary_class(total_class_area) order by total_class_area desc, lbl_19 asc)
        filter (relative_total_class_area > primary_relative_threshold()),
      []
    ) as primary_classes,
    coalesce(
      list((lbl_19).render_secondary_class(total_class_area) order by total_class_area desc, lbl_19 asc)
        filter (relative_total_class_area <= primary_relative_threshold() and relative_total_class_area >= marginal_relative_threshold()),
      []
    ) as secondary_classes,
    coalesce(
      list((lbl_19).render_marginal_class() order by total_class_area desc, lbl_19 asc)
        filter (relative_total_class_area < marginal_relative_threshold()),
      []
    ) as marginal_classes
  from class_areas
  group by patch_id
);

create or replace macro marginal_area_suffix () as (
  ' covering less than ' || (marginal_relative_threshold() * 100)::int || '% (' || (total_patch_area() * marginal_relative_threshold())::int  || ' sqm) of the total area.'
);

create or replace temporary table class_area_captions (
  patch_id text primary key,
  caption text not null
);

insert into class_area_captions (
  with res as (
    select
      patch_id,
      case when num_classes = 1 then
        'The image is fully covered by ' || primary_classes[1] || '.'
      else
        case when length(primary_classes) = 0 then
          ''
        else
          'The image primarily shows ' || primary_classes[1] ||
          case when length(primary_classes) = 1 then
            '.'
          else
            ', followed by ' || (primary_classes[2:]).join_strings() || '.'
          end
        end
        ||
        -- Add the secondary classes information
        case when length(secondary_classes) = 0 then
          ''
        when length(secondary_classes) = 1 then
          ' A smaller area is covered by ' || secondary_classes[1] || '.'
        else
          ' Smaller areas are covered by ' || (secondary_classes).join_strings() || '.'
        end
        ||
        -- Add the marginal class information
        case when length(marginal_classes) = 0 then
          ''
        when length(marginal_classes) = 1 then
          ' This image also contains a marginal area of ' || marginal_classes[1] || marginal_area_suffix() 
        else
          ' This image also contains marginal areas of ' || (marginal_classes).join_strings() || ', each ' || marginal_area_suffix()
        end
      end as caption
    from formatted_class_area_data
  -- If there is no primary class, I need to remove the leading space.
  ) select patch_id, trim(caption) as caption
  from res
);

with
  any_cte as (
    select
      *
    from
      class_area_captions
  )
select
  *
from
  non_zero_cte_check ('pass');

create or replace temporary table formatted_class_geom_area_data (
  patch_id text,
  lbl_19 lbl_19_type not null,
  total_class_area float not null,
  num_areas int not null,
  primary_areas float[] not null,
  secondary_areas float[] not null,
  marginal_areas float[] not null,

  primary key (patch_id, lbl_19),
  constraint number_check check (
    len(primary_areas) + len(secondary_areas) + len(marginal_areas) = num_areas
  )
);

insert into formatted_class_geom_area_data by name (
  select patch_id,
    lbl_19,
    total_class_area,
    num_geoms as num_areas,
    coalesce(
      list_sort(
        list_filter(area_geoms, lambda x : x / (1200 * 1200) > primary_relative_threshold()),
        'DESC'
      ),
      []
    ) as primary_areas,
    coalesce(
      list_sort(
        list_filter(area_geoms, lambda x : x / (1200 * 1200) <= primary_relative_threshold() and x / (1200 * 1200) >= marginal_relative_threshold()),
        'DESC'
      ),
      []
    ) as secondary_areas,
    coalesce(
      list_sort(
        list_filter(area_geoms, lambda x : x / (1200 * 1200) < marginal_relative_threshold()),
        'DESC'
      ),
      []
    ) as marginal_areas
  from class_areas
);

create or replace macro area_geom_prefix (lbl_19) as (
  'The ' || enquote(lbl_19) || ' is distributed over ' || num_to_string(num_areas) || ' individual areas, where '
);

create or replace macro num_to_string (n) as (
  case
    when n = 1 then 'one'
    when n = 2 then 'two'
    when n = 3 then 'three'
    when n = 4 then 'four'
    when n = 5 then 'five'
    when n = 6 then 'six'
    when n = 7 then 'seven'
    when n = 8 then 'eight'
    when n = 9 then 'nine'
    when n = 10 then 'ten'
    when n = 11 then 'eleven'
    when n = 12 then 'twelve'
    else n::text
  end
);

create or replace temporary table patch_class_geom_captions (
  patch_id text primary key,
  caption text not null
);

insert into patch_class_geom_captions (
  -- aggregate primary_caption, secondary_caption, marginal_caption per patch per lbl_19
  with help as (
    select
      patch_id,
      lbl_19,
      total_class_area,
      num_areas,
      ( ((length(primary_areas) > 0)::INT + (length(secondary_areas) > 0)::INT + (length(marginal_areas) > 0)::INT) = 1) as no_prefix_flag,
      case
        when num_areas = 1 then
          ''
        else
          case 
            when length(primary_areas) = 0 then
              ''
            when length(primary_areas) = 1 then
              num_to_string(length(primary_areas)) || ' is a larger area (' || render_area_sqm(primary_areas[1]) || ')'
            when length(primary_areas) > 1 and no_prefix_flag then --special case class is divided only in large areas
              'The ' || enquote(lbl_19) || ' is distributed over ' || num_to_string(num_areas) || ' individual large areas (' || list_transform (primary_areas, lambda x : render_area_sqm(x)).join_strings() || ')'
            when length(primary_areas) > 1 then
              num_to_string(length(primary_areas)) || ' are larger areas (' || list_transform (primary_areas, lambda x : render_area_sqm(x)).join_strings() || ')'
          end
      end as primary_caption,
      case
        when length(secondary_areas) = 0 then
          ''
        when length(secondary_areas) = 1 then
          num_to_string(length(secondary_areas)) || ' is a smaller area (' || render_area_sqm(secondary_areas[1]) || ')'
        when length(secondary_areas) > 1 and no_prefix_flag then --special case class is divided only in smaller areas
              'The ' || enquote(lbl_19) || ' is distributed over ' || num_to_string(num_areas) || ' individual smaller areas (' || list_transform (secondary_areas, lambda x : render_area_sqm(x)).join_strings() || ')'
        when length(secondary_areas) > 1 then
              num_to_string(length(secondary_areas)) || ' are smaller areas (' || list_transform (secondary_areas, lambda x : render_area_sqm(x)).join_strings() || ')'
      end as secondary_caption,
      case
        when length(marginal_areas) = 0 then
          ''
        when length(marginal_areas) = 1 then
          num_to_string(length(marginal_areas)) || ' is a marginal area'
        when length(marginal_areas) > 1 and no_prefix_flag then --special case class is divided only in marginal areas
              'The ' || enquote(lbl_19) || ' is distributed over ' || num_to_string(num_areas) || ' individual marginal areas'
        when length(marginal_areas) > 1 then
          num_to_string(length(marginal_areas)) || ' are marginal areas'
      end as marginal_caption
    from
      formatted_class_geom_area_data
  ),
  -- join primary, secondary, marginal captions to one caption per patch-lbl_19
  res as (
    select
      patch_id,
      lbl_19,
      case
        when num_areas = 1 then
          ''
        when no_prefix_flag then
          (primary_caption || secondary_caption || marginal_caption).trim() || '.'
        else
          area_geom_prefix(lbl_19) ||
          coalesce(
            list_filter([primary_caption, secondary_caption, marginal_caption], lambda x : x <> '').join_strings() || '.',
            ''
          )
      end as caption,
      total_class_area
    from
      help
  )
  select
    patch_id,
    coalesce(
      list_aggregate(
        list(caption order by total_class_area desc, lbl_19 asc) filter (caption <> ''),
        'string_agg',
        ' ' --chr(10)
      ),
      ''
    ) as caption
  from
    res
  group by
    patch_id
);

select p.patch_id, primary_areas, secondary_areas, marginal_areas, caption from patch_class_geom_captions p join formatted_class_geom_area_data f on p.patch_id = f.patch_id where caption <> '' limit 2;

with
  any_cte as (
    select
      *
    from
      class_area_captions
  )
select
  *
from
  non_zero_cte_check ('pass');


-- creating this intermediate result table to enforce
-- safety checks/constraints.
create or replace temporary table grouped_touching (
  patch_id text,
  element lbl_19_type,
  element_size float,
  neighbors lbl_19_type[] not null,
  primary key (patch_id, element),
  constraint non_duplicates check (
    list_sort(neighbors) = list_distinct(neighbors).list_sort()
  ),
  constraint non_empty check (
    length(neighbors) > 0
  ),
  constraint no_overlaps check (
    not list_contains(neighbors, element)
  )
);

insert into grouped_touching (
  with ordered_table as (
    select t.patch_id,
      l_total_class_area < r_total_class_area as l_is_smaller,
      case when l_is_smaller then
        l_lbl_19
      else
        r_lbl_19 
      end as smaller_element,
      case when l_is_smaller then
        r_lbl_19
      else
        l_lbl_19
      end as larger_element,
      case when l_is_smaller then
        l_total_class_area 
      else
        r_total_class_area
      end as smaller_area,
      case when l_is_smaller then
        r_total_class_area
      else
        l_total_class_area 
      end as larger_area
    from touching t, (
      select total_class_area as l_total_class_area
      from class_areas
      where t.patch_id = patch_id and t.l_lbl_19 = lbl_19
    ), (
      select total_class_area as r_total_class_area
      from class_areas
      where t.patch_id = patch_id and t.r_lbl_19 = lbl_19
    )
  ) select patch_id, larger_element, larger_area, list(smaller_element order by smaller_area desc, smaller_element asc) as neighbors
  from ordered_table
  group by patch_id, larger_element, larger_area
);

with num_res_pairs as (
  select count(*) as num_res from (select unnest(neighbors) from grouped_touching)
), num_touching_pairs as (
  select count(*) as num_touching from touching
) select case when num_res <> num_touching then error('Total number differs!') else 'ok' end as size_check
from num_res_pairs, num_touching_pairs;

create or replace temporary table touching_captions as (
  with ranked_grouped_touching as (
    select *, row_number() over (partition by patch_id order by element_size desc, element asc) as rank
    from grouped_touching
  ) select patch_id,
    string_agg(
      case
        when rank = 1 then
          (element).enquote() || ' borders ' || list_transform(neighbors, lambda el: el.enquote()).join_strings() || '.'
        when rank = 2 then
          ' Moreover, ' || (element).enquote() || ' is adjacent to ' || list_transform(neighbors, lambda el: el.enquote()).join_strings() || '.'
        when rank = 3 then
          ' In addition, ' || (element).enquote() || ' is next to ' || list_transform(neighbors, lambda el: el.enquote()).join_strings() || '.'
        else
          ' Further, ' || (element).enquote() || ' borders ' || list_transform(neighbors, lambda el: el.enquote()).join_strings() || '.'
      end,
      '' order by element_size desc
    ) as caption
  from ranked_grouped_touching
  group by patch_id
);

with
  any_cte as (
    select
      *
    from
      touching_captions
  )
select
  *
from
  non_zero_cte_check ('pass');

create or replace temporary table country_and_season_captions as (
  select
    patch_id,
    'The image was taken during ' || season || ' in ' || country || '.' as caption
  from
    patch_metadata
);

with
  any_cte as (
    select
      *
    from
      country_and_season_captions
  )
select
  *
from
  non_zero_cte_check ('pass');

create or replace temporary table season_only_captions as (
  select patch_id,
    'The image was taken during ' || season || '.' as caption
  from patch_metadata
);

create or replace temporary table climate_zone_captions as (
  select
    patch_id,
    'The associated climate zone is ' || (climate).lower().enquote() || '.' as caption
  from
    patch_climate_zones
);

with
  any_cte as (
    select
      *
    from
      climate_zone_captions
  )
select
  *
from
  non_zero_cte_check ('pass');

create
or replace temporary table captions (
  patch_id varchar primary key,
  caption varchar not null check (caption <> ''),
);

-- touching non-zero but class-area is
insert into
  captions (
    with
      res_from_fully_labeled_with_snowy_cloudy as (
        select
          patch_id,
          ([
            class_area_captions.caption,  
            coalesce(touching_captions.caption, ''),
            coalesce(patch_class_geom_captions.caption, ''),
            country_and_season_captions.caption,
            coalesce(climate_zone_captions.caption, ''),
          ]).list_filter(lambda el: el <> '').array_to_string(' ')
        from
          bigearthnet_fully_labeled_patches ref_patches
          left join class_area_captions using (patch_id)
          left join touching_captions using (patch_id)
          left join patch_class_geom_captions using (patch_id)
          left join country_and_season_captions using (patch_id)
          left join climate_zone_captions using (patch_id)
      )
    select
      *
    from
      res_from_fully_labeled_with_snowy_cloudy
    where
      patch_id not in (
        select
          patch_id
        from
          snow_cloud_or_shadow_patches
      )
  );

-- ensure deterministic output!
set
  threads = 1;

copy (
  select
    *
  from
    captions
  order by
    all
) to '/tmp/template_captions.parquet' (format 'parquet', codec 'zstd');


.shell sha256sum '/tmp/template_captions.parquet' > /tmp/template_captions.out;

create or replace temporary table template_captions_hash as (
  select sha256
  from read_csv('/tmp/template_captions.out', header=false, columns={'sha256': varchar, 'file': varchar}, delim='  ')
);

select
  case
    when count(sha256) = 0 then '✅ reproduced the result from an earlier run'
    else error('Hashes differ! Previous hash was: 138eb31a8557372ec9c47004c52c26d6e9fffe0db952a3245bbd2bee6566788c \n ' || 'current is: ' || first(sha256))
  end as result
  from template_captions_hash
  where sha256 <> '138eb31a8557372ec9c47004c52c26d6e9fffe0db952a3245bbd2bee6566788c';


copy (
  select * from template_captions_hash
) to '/tmp/template_captions.sha256' (HEADER false);

.shell mv '/tmp/template_captions.parquet' "$DEVENV_ROOT/data/"
.shell mv '/tmp/template_captions.sha256' "$DEVENV_ROOT/hashes/"

reset threads;
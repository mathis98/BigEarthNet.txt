load spatial;

create or replace table out_area_questions (
  patch_id text not null,
  lbl_19 lbl_19_type not null,
  abs_area float not null check (abs_area > 0.0 and abs_area <= (1200.0*1200.0)),
  rel_area float not null check (rel_area >= 0.0 and rel_area <= 1.0),
  num_geoms int not null,
  lower_bound decimal(2, 1) not null check (lower_bound in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]),
  upper_bound decimal(2, 1) not null check (upper_bound in [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]),
  answer text generated always as (
    case
      when rel_area > lower_bound and rel_area <= upper_bound then 'yes'
      else 'no'
    end
  ),
  difficulty text generated always as (
    case
      when num_geoms > 1 then 'hard'
      else 'easy'
    end
  ),
  constraint valid_bounds check (lower_bound + 0.1 = upper_bound),
  unique (patch_id, lbl_19, lower_bound)
);

COMMENT ON TABLE out_area_questions IS 'This table contains area-based questions and
answers for each present land cover class in each patch. The questions are based around
buckets of total relative area coverage, with a bucket size of 10%. For each patch_id and
present class, there is a lower_bound and upper_bound defining the bucket, and the corresponding
answer (yes/no). Additionally, we defined difficulty for each question based on the number of
polygons (geometries) that the class is spread across: iff the class is spread across two or more
polygons, the difficulty becomes hard.
';

insert into out_area_questions (
  with class_areas_short as (
    select
      patch_id,
      lbl_19,
      total_class_area as abs_area,
      total_class_area / total_patch_area() as rel_area,
      num_geoms
    from
      class_areas
  )
  select
    *,
    0.0 as lower_bound,
    0.1 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.1 as lower_bound,
    0.2 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.2 as lower_bound,
    0.3 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.3 as lower_bound,
    0.4 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.4 as lower_bound,
    0.5 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.5 as lower_bound,
    0.6 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.6 as lower_bound,
    0.7 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.7 as lower_bound,
    0.8 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.8 as lower_bound,
    0.9 as upper_bound,
  from class_areas_short
  union all
  select
    *,
    0.9 as lower_bound,
    1.0 as upper_bound,
  from class_areas_short
  order by patch_id, lbl_19, lower_bound
);
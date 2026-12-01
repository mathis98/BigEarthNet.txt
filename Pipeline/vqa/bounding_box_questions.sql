load spatial;

create
or replace macro calc_relative_length(x, x_min, x_max) as (
  abs(x_min - x) / abs(x_max - x_min)
);

set
  variable ben_grid_file = (
    select
      getenv ('DEVENV_ROOT') || '/data/bigearthnet_grid.gpkg'
  );

create or replace temporary view ben_grid as (
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32629')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32631')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32632')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32633')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32634')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32635')
  union
  select *
  from st_read(getvariable('ben_grid_file'), layer='EPSG:32636')
);

create or replace macro lower_bound_geom_area_for_bb () as (0.01); -- geometry must cover at least 1% of the patch area to be considered for bounding box generation
create or replace macro upper_bound_geom_area_for_bb () as (0.5); -- geometry must cover at most 50% of the patch area to be considered for bounding box generation
create or replace macro lower_bound_relative_geom_to_bb_area () as (0.4); -- relative geometry area to it's sourrounding bounding box must be at least 40% to be considered for bounding box generation

create
  or replace table patch_geom_bb (
    patch_id text not null,
    lbl_19 lbl_19_type not null,
    geom_idx int not null,
    bb_top_left_x_rel float not null check (bb_top_left_x_rel between 0.0 and 1.0 and bb_top_left_x_rel < bb_bottom_right_x_rel),
    bb_top_left_y_rel float not null check (bb_top_left_y_rel between 0.0 and 1.0 and bb_top_left_y_rel < bb_bottom_right_y_rel),
    bb_bottom_right_x_rel float not null check (bb_bottom_right_x_rel between 0.0 and 1.0),
    bb_bottom_right_y_rel float not null check (bb_bottom_right_y_rel between 0.0 and 1.0),
    is_max_area boolean not null,
    is_min_area boolean not null,
    unique (patch_id, lbl_19, geom_idx)
);

COMMENT ON TABLE patch_geom_bb IS 'This table contains bounding boxes (BB) for instances of land cover classes in patches.
The BB is generated from the geometry of the land cover class instance and is represented by its top left and bottom right coordinates relative to the patch.
The BB is only generated for instances that cover at least 1% and at most 50% of the patch area and where the relative area of the geometry to its bounding box is at least 40%.
For instances that cover 1% of the patch area, we filter out instances where the aspect ratio of the bounding box is > 3.
We also filter out instances, where the bounding box goes over the whole image.
The table also contains information about whether the BB corresponds to the instance with the maximum or minimum area (important if multiple instances exist for the same patch and class).';

with
  no_snow_fully_labeled_patches as (
    select
      distinct patch_id
    from
      bigearthnet_fully_labeled_patches
    where
      patch_id not in (select patch_id from snow_cloud_or_shadow_patches)
  ),
  patch_label_geom_only_once as (
    select
      c.patch_id,
      lbl_19,
      -- relative_total_class_area is rounded to two decimals, therefore recalculation is necessary to avoid rounding issues
      -- i.e. if relative_total_class_area is < 0.005 it would be rounded to 0.00
      (total_class_area / total_patch_area()) as relative_geom_area
    from
      no_snow_fully_labeled_patches ns join class_areas c on (ns.patch_id = c.patch_id)
    where
      num_geoms = 1 and
      relative_geom_area between lower_bound_geom_area_for_bb() and upper_bound_geom_area_for_bb()
  ),
  geoms_more_than_once as (
    select
      g.patch_id,
      lbl_19,
      geom_idx,
      st_area (geom) / total_patch_area() as relative_geom_area,
      geom
    from
      no_snow_fully_labeled_patches ns join bigearthnet_geoms_from_fully_labeled g on (ns.patch_id = g.patch_id)
    where
      (g.patch_id, lbl_19) NOT IN (select patch_id, lbl_19 from patch_label_geom_only_once)
  ),
  -- Sort by relative area to find largest and smallest geometry per patch_id, lbl_19 combination
  ranked_bb_geom_more_than_once as (
    select
      *,
      row_number() over (partition by patch_id, lbl_19 order by relative_geom_area desc) as rn_max,
      row_number() over (partition by patch_id, lbl_19 order by relative_geom_area asc) as rn_min
    from
      geoms_more_than_once
  ),
  bb_geom_more_than_once as (
    select
      patch_id,
      lbl_19,
      geom_idx,
      st_extent (geom) as geom_bb,
      relative_geom_area,
      st_area (geom) / st_area (geom_bb) as relative_geom_to_bb_area,
      case when rn_max = 1 then true else false end as is_max_area,
      case when rn_min = 1 then true else false end as is_min_area
    from
      ranked_bb_geom_more_than_once
    where
      (rn_max = 1 or rn_min = 1)
      and
      relative_geom_area between lower_bound_geom_area_for_bb() and upper_bound_geom_area_for_bb()
      and st_area (geom) / st_area (geom_bb) >= lower_bound_relative_geom_to_bb_area()
  ),
  -- After filtering, there might be entries, where another geom for the same patch_id, lbl_19 combination has the SAME area as the max or min area geom
  bb_geom_more_than_once_filtered_same_area as (
    select
      *
    from bb_geom_more_than_once b
    where
      case
        when (is_max_area or is_min_area) then
          NOT EXISTS (
            select 1
            from bigearthnet_geoms_from_fully_labeled
            where
              patch_id = b.patch_id and
              lbl_19 = b.lbl_19 and
              geom_idx <> b.geom_idx and
              (st_area (geom) / total_patch_area()) = b.relative_geom_area
          )
        else true
      end
  ),
  bb_geom_only_once as (
    select
      g.patch_id,
      g.lbl_19,
      g.geom_idx,
      st_extent (geom) as geom_bb,
      relative_geom_area,
      st_area (geom) / st_area (geom_bb) as relative_geom_to_bb_area,
      false as is_max_area,
      false as is_min_area
    from
      bigearthnet_geoms_from_fully_labeled g join patch_label_geom_only_once p on (g.patch_id = p.patch_id and g.lbl_19 = p.lbl_19)
    where  
    st_area (geom) / st_area (geom_bb) >= lower_bound_relative_geom_to_bb_area()
  ),
  joined_bb_geoms as (
    select * from bb_geom_only_once
    union all
    select * from bb_geom_more_than_once_filtered_same_area
  ),
  patch_geom_bb_helper as (
    select
      g.patch_id,
      g.lbl_19,
      g.geom_idx,
      st_xmin (geom_bb) as bb_min_x,
      st_ymin (geom_bb) as bb_min_y,
      st_xmax (geom_bb) as bb_max_x,
      st_ymax (geom_bb) as bb_max_y,
      relative_geom_area,
      relative_geom_to_bb_area,
      st_xmin (geom) as patch_min_x,
      st_ymin (geom) as patch_min_y,
      st_xmax (geom) as patch_max_x,
      st_ymax (geom) as patch_max_y,
      is_max_area,
      is_min_area      
    from
      joined_bb_geoms g join ben_grid p on (g.patch_id = p.patch_id)
    where
      -- filter out BB where the geom covers <= 1% of the patch area and the aspect ratio is too stretched
      case
        when relative_geom_area <= 0.01 then
          abs(bb_max_y - bb_min_y) / abs(bb_max_x - bb_min_x) between (1.0/3.0) and 3.0
        else true
      end
  )
insert into patch_geom_bb by name (
  select
    patch_id,
    lbl_19,
    geom_idx,
    is_max_area,
    is_min_area,
    -- relative BB coordinates
    -- for min values always round down, for max values always round up, such that the geom is always fully contained in the BB
    -- round to the 2nd decimal place to avoid too complex values for LLMs
    floor (calc_relative_length(bb_min_x, patch_min_x, patch_max_x) * 100) / 100 as bb_top_left_x_rel,
    floor (calc_relative_length(bb_max_y, patch_max_y, patch_min_y) * 100) / 100 as bb_top_left_y_rel,
    ceil (calc_relative_length(bb_max_x, patch_min_x, patch_max_x) * 100) / 100 as bb_bottom_right_x_rel,
    ceil (calc_relative_length(bb_min_y, patch_max_y, patch_min_y) * 100) / 100 as bb_bottom_right_y_rel,
  from patch_geom_bb_helper
);

-- Remove entries where the BB goes over the whole patch
-- Because of the shape of instances, the BB might be over the whole patch, even if the instance is not. This is not useful for LLMs, because it does not provide any information about the instance.
delete from patch_geom_bb
where bb_top_left_x_rel = 0.0 and bb_top_left_y_rel = 0.0 and bb_bottom_right_x_rel = 1.0 and bb_bottom_right_y_rel = 1.0;
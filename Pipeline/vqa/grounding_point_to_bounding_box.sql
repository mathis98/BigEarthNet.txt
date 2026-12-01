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
  or replace table grounding_point_to_bb (
    patch_id text not null,
    lbl_19 lbl_19_type not null,
    geom_idx int not null,
    bb_top_left_x_rel float not null check (bb_top_left_x_rel between 0.0 and 1.0 and bb_top_left_x_rel < bb_bottom_right_x_rel),
    bb_top_left_y_rel float not null check (bb_top_left_y_rel between 0.0 and 1.0 and bb_top_left_y_rel < bb_bottom_right_y_rel),
    bb_bottom_right_x_rel float not null check (bb_bottom_right_x_rel between 0.0 and 1.0),
    bb_bottom_right_y_rel float not null check (bb_bottom_right_y_rel between 0.0 and 1.0),
    ref_point_x_rel float not null,
    ref_point_y_rel float not null
);

COMMENT ON TABLE grounding_point_to_bb IS 'This table contains bounding boxes (BB) for instances of land cover classes in patches.
The BB is generated from the geometry of the land cover class instance and is represented by its top left and bottom right coordinates relative to the patch.
The BB is only generated for instances 1) that cover at least 1% and at most 50% of the patch area, 2) where the relative area of the geometry to its bounding box is at least 40%, and
3) where the centroid of the geometry is within the geometry (with a buffer of 20m to account for precision issues).
The centroid of the geometry will become the reference point for the grounding question and is represented by its coordinates relative to the top left corner of the patch.';

with
  no_snow_fully_labeled_patches as (
    select
      distinct patch_id
    from
      bigearthnet_fully_labeled_patches
    where
      patch_id not in (select patch_id from snow_cloud_or_shadow_patches)
  ),
  -- get centroids and bounding boxes for geoms that are within the area bounds
  geom_centroid_bb as (
    select
      g.patch_id, lbl_19, geom_idx,
      st_centroid (geom) as centroid,
      st_extent (geom) as geom_bb,
      st_area (geom) / st_area (geom_bb) as relative_geom_to_bb_area,
      st_area (geom) as geom_area,
      epsg_code
    from
      bigearthnet_geoms_from_fully_labeled g join no_snow_fully_labeled_patches ns on (g.patch_id = ns.patch_id)
    where
      (st_area (geom) / total_patch_area()) between lower_bound_geom_area_for_bb() and upper_bound_geom_area_for_bb() and
      st_area (geom) / st_area (geom_bb) >= lower_bound_relative_geom_to_bb_area() and
      -- ensure that the centroid is actually within the geometry
      -- apply a buffer of 20m to account for centroids that lie very close to the border and could fall outside due to precision issues with rounding to 2 decimal points
      -- all CRS of BigEarthNet have unit in meters, so the unit for the buffer is meters as well
      ST_WithinProperly (st_buffer (centroid, 20, 8, 'cap_round', 'join_round', 1), geom)
  ),
  patch_helper as (
    select
      g.patch_id,
      g.lbl_19,
      g.geom_idx,
      st_xmin (geom_bb) as bb_min_x,
      st_ymin (geom_bb) as bb_min_y,
      st_xmax (geom_bb) as bb_max_x,
      st_ymax (geom_bb) as bb_max_y,
      st_xmin (geom) as patch_min_x,
      st_ymin (geom) as patch_min_y,
      st_xmax (geom) as patch_max_x,
      st_ymax (geom) as patch_max_y,
      st_x (centroid) as centroid_x,
      st_y (centroid) as centroid_y
    from
      geom_centroid_bb g join ben_grid p on (g.patch_id = p.patch_id)
  )
insert into grounding_point_to_bb by name (
  select
    patch_id,
    lbl_19,
    geom_idx,
    -- for min values always round down, for max values always round up, such that the geom is always fully contained in the BB
    -- round to the 2nd decimal place to avoid too complex values for LLMs
    -- 0.01 relates to 12m in the original coord system, which is slightly larger than the pixel size of 10m -> error margin is ~ 1.2 pixel
    floor (calc_relative_length(bb_min_x, patch_min_x, patch_max_x) * 100) / 100 as bb_top_left_x_rel,
    floor (calc_relative_length(bb_max_y, patch_max_y, patch_min_y) * 100) / 100 as bb_top_left_y_rel,
    ceil (calc_relative_length(bb_max_x, patch_min_x, patch_max_x) * 100) / 100 as bb_bottom_right_x_rel,
    ceil (calc_relative_length(bb_min_y, patch_max_y, patch_min_y) * 100) / 100 as bb_bottom_right_y_rel,

    round (calc_relative_length(centroid_x, patch_min_x, patch_max_x), 2) as ref_point_x_rel,
    round (calc_relative_length(centroid_y, patch_max_y, patch_min_y), 2) as ref_point_y_rel
  from patch_helper
);
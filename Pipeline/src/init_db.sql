load spatial;

create
or replace macro non_zero_cte_check (error_msg) as table (
  from
    any_cte
  select
    case
      when count(*) = 0 then error (error_msg)
      else 'non-zero test passed'
    end as result
);

create
or replace macro zero_cte_check (error_msg) as table (
  from
    any_cte
  select
    case
      when count(*) <> 0 then error (error_msg)
      else 'zero-length test passed'
    end as result
);

-- For details, see: https://bigearth.net/static/documents/Description_BigEarthNet_v2.pdf
create
or replace macro patch_id_extract_aquisition_time (patch_id) as (
  (patch_id).regexp_extract ('[^_]+_MSIL2A_([^_]+)_', ['timestamp']).timestamp.strptime ('%Y%m%dT%H%M%S')
);

create
or replace macro date_to_meterological_season (dt) as (
  case
    when dt between make_date(
      extract(
        year
        from
          dt
      )::int,
      3,
      1
    ) and make_date(
      extract(
        year
        from
          dt
      )::int,
      5,
      31
    )  then 'spring'
    when dt between make_date(
      extract(
        year
        from
          dt
      )::int,
      6,
      1
    ) and make_date(
      extract(
        year
        from
          dt
      )::int,
      8,
      31
    )  then 'summer'
    when dt between make_date(
      extract(
        year
        from
          dt
      )::int,
      9,
      1
    ) and make_date(
      extract(
        year
        from
          dt
      )::int,
      11,
      30
    )  then 'fall'
    else 'winter'
  end
);

-- Use enum for higher performance, better compression, and implicit checks
-- The order is important for sorting!
-- the enum order defines how the result is sorted!
drop type if exists lbl_19_type cascade;

create type lbl_19_type as enum(
  'Agro-forestry areas',
  'Arable land',
  'Beaches, dunes, sands',
  'Broad-leaved forest',
  'Coastal wetlands',
  'Complex cultivation patterns',
  'Coniferous forest',
  'Industrial or commercial units',
  'Inland waters',
  'Inland wetlands',
  'Land principally occupied by agriculture, with significant areas of natural vegetation',
  'Marine waters',
  'Mixed forest',
  'Moors, heathland and sclerophyllous vegetation',
  'Natural grassland and sparsely vegetated areas',
  'Pastures',
  'Permanent crops',
  'Transitional woodland, shrub',
  'Urban fabric'
);

create or replace view classes_19 as (
  select
    unnest(enum_range(NULL::lbl_19_type))::lbl_19_type as lbl_19
);

-- This is just to ensure that everything works out of the box and we don't accidentally have unknown values.
drop type if exists lbl_43_type cascade;

create type lbl_43_type as enum(
  'Agro-forestry areas',
  'Airports',
  'Annual crops associated with permanent crops',
  'Bare rock',
  'Beaches, dunes, sands',
  'Broad-leaved forest',
  'Burnt areas',
  'Coastal lagoons',
  'Complex cultivation patterns',
  'Coniferous forest',
  'Construction sites',
  'Continuous urban fabric',
  'Discontinuous urban fabric',
  'Dump sites',
  'Estuaries',
  'Fruit trees and berry plantations',
  'Green urban areas',
  'Industrial or commercial units',
  'Inland marshes',
  'Intertidal flats',
  'Land principally occupied by agriculture, with significant areas of natural vegetation',
  'Mineral extraction sites',
  'Mixed forest',
  'Moors and heathland',
  'Natural grassland',
  'Non-irrigated arable land',
  'Olive groves',
  'Pastures',
  'Peatbogs',
  'Permanently irrigated land',
  'Port areas',
  'Rice fields',
  'Road and rail networks and associated land',
  'Salines',
  'Salt marshes',
  'Sclerophyllous vegetation',
  'Sea and ocean',
  'Sparsely vegetated areas',
  'Sport and leisure facilities',
  'Transitional woodland/shrub',
  'Vineyards',
  'Water bodies',
  'Water courses'
);

create or replace view classes_43 as (
  select
    unnest(enum_range(NULL::lbl_43_type))::lbl_43_type as lbl_43
);

create
or replace temporary table dn_to_ben43_name (
  dn int primary key,
  ben43_name text not null check (ben43_name <> '')
);

-- https://www.eea.europa.eu/en/analysis/publications/cor0-landcover
insert into
  dn_to_ben43_name
values
  (111, 'Continuous urban fabric'),
  (112, 'Discontinuous urban fabric'),
  (121, 'Industrial or commercial units'),
  (122, 'Road and rail networks and associated land'),
  (123, 'Port areas'),
  (124, 'Airports'),
  (131, 'Mineral extraction sites'),
  (132, 'Dump sites'),
  (133, 'Construction sites'),
  (141, 'Green urban areas'),
  (142, 'Sport and leisure facilities'),
  (211, 'Non-irrigated arable land'),
  (212, 'Permanently irrigated land'),
  (213, 'Rice fields'),
  (221, 'Vineyards'),
  (222, 'Fruit trees and berry plantations'),
  (223, 'Olive groves'),
  (231, 'Pastures'),
  (
    241,
    'Annual crops associated with permanent crops'
  ),
  (242, 'Complex cultivation patterns'),
  (
    243,
    'Land principally occupied by agriculture, with significant areas of natural vegetation'
  ),
  (244, 'Agro-forestry areas'),
  (311, 'Broad-leaved forest'),
  (312, 'Coniferous forest'),
  (313, 'Mixed forest'),
  (321, 'Natural grassland'),
  (322, 'Moors and heathland'),
  (323, 'Sclerophyllous vegetation'),
  (324, 'Transitional woodland/shrub'),
  (331, 'Beaches, dunes, sands'),
  (332, 'Bare rock'),
  (333, 'Sparsely vegetated areas'),
  (334, 'Burnt areas'),
  --- (335, 'Glaciers and perpetual snow'), <- NOT INCLUDED IN BIGEARTHNET!
  (411, 'Inland marshes'),
  (412, 'Peatbogs'),
  (421, 'Salt marshes'),
  (422, 'Salines'),
  (423, 'Intertidal flats'),
  (511, 'Water courses'),
  (512, 'Water bodies'),
  (521, 'Coastal lagoons'),
  (522, 'Estuaries'),
  (523, 'Sea and ocean'),
  (999, 'UNLABELED');

create
or replace temporary table dn_to_ben19_name (
  dn int primary key,
  ben19_name text not null check (ben19_name <> '')
);

insert into
  dn_to_ben19_name
values
  (111, 'Urban fabric'),
  (112, 'Urban fabric'),
  (121, 'Industrial or commercial units'),
  (122, 'UNLABELED'),
  (123, 'UNLABELED'),
  (124, 'UNLABELED'),
  (131, 'UNLABELED'),
  (132, 'UNLABELED'),
  (133, 'UNLABELED'),
  (141, 'UNLABELED'),
  (142, 'UNLABELED'),
  (211, 'Arable land'),
  (212, 'Arable land'),
  (213, 'Arable land'),
  (221, 'Permanent crops'),
  (222, 'Permanent crops'),
  (223, 'Permanent crops'),
  (231, 'Pastures'),
  (241, 'Permanent crops'),
  (242, 'Complex cultivation patterns'),
  (
    243,
    'Land principally occupied by agriculture, with significant areas of natural vegetation'
  ),
  (244, 'Agro-forestry areas'),
  (311, 'Broad-leaved forest'),
  (312, 'Coniferous forest'),
  (313, 'Mixed forest'),
  (
    321,
    'Natural grassland and sparsely vegetated areas'
  ),
  (
    322,
    'Moors, heathland and sclerophyllous vegetation'
  ),
  (
    323,
    'Moors, heathland and sclerophyllous vegetation'
  ),
  (324, 'Transitional woodland, shrub'),
  (331, 'Beaches, dunes, sands'),
  (332, 'UNLABELED'),
  (
    333,
    'Natural grassland and sparsely vegetated areas'
  ),
  (334, 'UNLABELED'),
  (335, 'UNLABELED'),
  (411, 'Inland wetlands'),
  (412, 'Inland wetlands'),
  (421, 'Coastal wetlands'),
  (422, 'Coastal wetlands'),
  (423, 'UNLABELED'),
  (511, 'Inland waters'),
  (512, 'Inland waters'),
  (521, 'Marine waters'),
  (522, 'Marine waters'),
  (523, 'Marine waters'),
  (999, 'UNLABELED');

set
  variable inp_file = (
    select
      getenv ('DEVENV_ROOT') || '/data/reference_maps.parquet'
  );

create
or replace table bigearthnet_geoms_from_fully_labeled (
  patch_id text not null,
  lbl_19 lbl_19_type not null check (lbl_19 <> 'UNLABELED'),
  geom_idx int not null,
  epsg_code int not null,
  geom geometry check (st_isvalid (geom::geometry)), -- st_srid(geom)
  unique (patch_id, lbl_19, geom_idx)
);

comment on table bigearthnet_geoms_from_fully_labeled is 'This table contains only the geometries from
patches that were used in the classification dataset
AND:
- It only contains patches that are _fully_ labeled, or put differently, those that contained unlabeled areas
were removed. Either those that were at the border OR that got UNLABELED regions due to the 43- to 19-label conversion.
- It uses the 19-label nomenclature and has already merged neighboring geometries that now share the same label,
meaning that each patch_id + lbl pair is a _distinct_ area but _not_ unique per patch, as the same class could
be in the top-left and lower-right part within the same patch!
- It also ensures that the SRID is set and that the geometry itself is valid
- The patch_id is already materialized as a text string (only relevant for those familiar with the BEN pipeline).

NOTE: The table contains patches that are partially covered by seasonal snow or clouds/cloud shadows!
';

-- should this be written to a parquet file?
-- No, since this will be the table that all other work relies upon.
-- The only 'input' for this pipeline is the `reference_maps.parquet` file
insert into
  bigearthnet_geoms_from_fully_labeled by name (
    with
      inp as (
        select
          *
        from
          read_parquet (getvariable ('inp_file'))
          natural join dn_to_ben19_name
      ),
      no_unlabeled_area as (
        select
          *
        from
          inp inp1
        where
          not exists (
            select
              1
            from
              inp inp2
            where
              inp1.patch = inp2.patch
              and inp2.ben19_name = 'UNLABELED'
          )
      ),
      class_merged_geoms as (
        select
          patch,
          epsg_code,
          ben19_name,
          epsg_code,
          st_union_agg (geometry) as geom
        from
          no_unlabeled_area
        group by
          patch,
          epsg_code,
          ben19_name,
      ),
      -- now we can merge the 'touching' geoms that have the _same_
      -- class and should be considered a single region.
      cleaned_geoms as (
        select
          patch,
          epsg_code,
          ben19_name,
          epsg_code,
          unnest(st_dump (geom)).geom as geom
        from
          class_merged_geoms
      ),
      -- to differenciate the individual geometries
      -- for each class, we need to assign a _reproducible_
      -- index via order by.
      indexed_geoms as (
        select
          *,
          row_number() over (
            partition by
              patch,
              ben19_name
            order by
              patch,
              ben19_name,
              epsg_code,
              geom
          ) as geom_idx
        from
          cleaned_geoms
      )
    select
      patch.replace ('_reference_map', '') as patch_id,
      ben19_name as lbl_19,
      epsg_code,
      geom_idx,
      geom
    from
      indexed_geoms
    order by
      patch_id,
      ben19_name,
      indexed_geoms
  );

create or replace view bigearthnet_fully_labeled_patches as (
  select distinct
    patch_id
  from
    bigearthnet_geoms_from_fully_labeled
);

create
or replace macro total_patch_area () as (120 * 120 * 10 * 10);

-- Here we are taking advantage of the knowledge that all our
-- BigEarthNet patches have a projected CRS with `m` as the underlying unit.
-- This means that we can "ignore" the CRS if we are calculating the total
-- area for each individual patch.
with
  area_per_patch as (
    select
      patch_id,
      st_area (st_union_agg (geom)) as area
    from
      bigearthnet_geoms_from_fully_labeled
    group by
      patch_id
  )
select
  case
    when min(area) <> max(area) then error (
      'minimal and maximal area of label polygons per patch are different!'
    )
    when max(area) <> total_patch_area () then error ('total patch area is different to expected area')
    else 'Success: All patches cover an expected amount of area'
  end as area_test
from
  area_per_patch;

create
or replace macro title (txt) as ((txt[1]).upper () || txt[2:]);

set
  variable metadata_file = (
    select
      getenv ('DEVENV_ROOT') || '/data/metadata.parquet'
  );

set
  variable metadata_snowy_cloudy_file = (
    select
      getenv ('DEVENV_ROOT') || '/data/metadata_for_patches_with_snow_cloud_or_shadow.parquet'
  );

create
or replace table snow_cloud_or_shadow_patches as (
  select
    patch_id
  from
    read_parquet (getvariable ('metadata_snowy_cloudy_file'))
);

comment on table snow_cloud_or_shadow_patches is 'The patch_id that are partially
covered by snow, clouds, or cloud shadows. The list is derived from the upstream parquet file:
- `metadata_for_patches_with_snow_cloud_or_shadow.parquet`
';

create
or replace table patch_metadata (
  patch_id text primary key,
  country text,
  acquisition_date date generated always as ((patch_id).patch_id_extract_aquisition_time ()),
  season text generated always as (
    (patch_id).patch_id_extract_aquisition_time ().date_to_meterological_season ().title ()
  )
);

comment on table patch_metadata is 'Patch metadata table from the `metadata.parquet`
file that includes the `patch_id`, `country`, `acquision_time`, and `season` information,
where the latter two columns are automatically inferred from the `patch_id`.
`country` and `season` are also title-cased.
The table DOES contain the contents of BOTH `metadata.parquet` AND `metadata_for_patches_with_snow_cloud_or_shadow.parquet`!

We use the _upstream_ country definition for consistency.
This means we are inheriting some _upstream_ errors.
BigEarthNet v1 defined 10 countries and assigned all patches to those countries.
If a few patches of a larger tile were _outside_ of these 10 countries, they would
_still_ be assigned to the closest country and _not_ the actual country the patch
belongs to.
';

insert into
  patch_metadata by name (
    with
      all_metadata as (
        select
          *
        from
          read_parquet (getvariable ('metadata_file'))
        union
        select
          *
        from
          read_parquet (getvariable ('metadata_snowy_cloudy_file'))
      )
    select
      patch_id,
      title (country) as country
    from
      all_metadata
  );

with
  m_len as (
    select
      count(*) as patches_with_metadata
    from
      patch_metadata
  ),
  t_len as (
    select
      count(distinct patch) as total_patches
    from
      read_parquet (getvariable ('inp_file'))
  )
select
  case
    when total_patches = patches_with_metadata then 'No patches have missing metadata'
    else error ('Missing')
  end as 'missing metadata test'
from
  m_len,
  t_len;

set
  variable climate_zone_file = (
    select
      getenv ('DEVENV_ROOT') || '/data/patch_climate_zones.parquet'
  );

set
  variable closest_climate_zone_file = (
    select
      getenv ('DEVENV_ROOT') || '/data/patch_closest_climate_zones.parquet'
  );

create
or replace table patch_climate_zones (
  patch_id varchar primary key,
  climate varchar not null check ((climate).split (',').length () >= 2),
  latitude double,
  longitude double
);

insert into
  patch_climate_zones by name (
    select
      *
    from
      read_parquet (getvariable ('climate_zone_file'))
      union
      select *
      from read_parquet(getvariable('closest_climate_zone_file'))
  );

comment on table patch_climate_zones is 'This tables contains
the exact patch climate zone and the closest approximate climate zone
for patches that are strictly speaking not associated with a climate zone.
The climate zone are not encoded in any way.
The official definition such as `Cold, no dry season, warm summer` is used.';

create
or replace macro fixed_shared_buffer () as (
  select
    0.05
);

-- https://postgis.net/docs/ST_Buffer.html
-- https://github.com/duckdb/duckdb_spatial/blob/4ec3300a85421527e2959eefe1bba1b9ce2180ce/docs/src/functions/scalar/st_buffer.md?plain=1#L4
-- mitre_limit should be twice of the buffer to ensure that the
-- 'segmentation-style' geometries are extended as one would expect
-- ok, technically, the mitre_limit only needs to be pixel-width + sqrt(pixel-width) but larger
-- limits don't hurt
create
or replace macro apply_seg_buffer (geom, buffer) as (
  st_buffer (
    geom,
    buffer,
    8,
    'CAP_SQUARE',
    'JOIN_MITRE',
    (2.0 * buffer)
  )
);

-- REMEMBER: This has a symmetric output! If 'A' touches 'B', then 'B' also touched 'A'!
-- and this also includes pairs multiple times if distinct geometries are touching, like
-- 'A1' touched 'B1' and 'A2' touched 'B2' due to `geom_idx`.
create
or replace temporary table safe_touching_geom_pairs as (
  with
    buffered_geoms_from_fully_labeled as (
      select
        *,
        apply_seg_buffer (geom, fixed_shared_buffer ()) as buf_geom
      from
        bigearthnet_geoms_from_fully_labeled
    )
  select
    b1.patch_id,
    b1.geom_idx as l_geom_idx,
    b2.geom_idx as r_geom_idx,
    b1.lbl_19 as l_lbl_19,
    b2.lbl_19 as r_lbl_19,
    st_area (st_intersection (b1.buf_geom, b2.buf_geom)) as intersection_area,
    case
      when st_touches (b1.geom, b2.geom) = false then error (
        'Touching geometries must actually touch each other'
      )
      else true
    end as base_geoms_touch
  from
    buffered_geoms_from_fully_labeled b1
    join buffered_geoms_from_fully_labeled b2 on b1.patch_id = b2.patch_id
  where
    -- Only interested in those that are "intersecting" with each other
    -- after the buffering.
    st_intersects (b1.buf_geom, b2.buf_geom)
    -- Not interested in self-intersections and intersections of the same class
    and b1.lbl_19 <> b2.lbl_19
    -- Now we need to define a threshold of the intersection area.
    -- For simplicity, let's assume we have a horizontal border
    -- with the buffer applied to both geometries, we get a 'height' of 2 * fixed_shared_buffer.
    -- How wide should the shared border at least be to be considered a shared border?
    -- let's select 100m for now as minimal width,
    -- as this is the minimum width of linear elements according to the CLC source
    -- so this would correspond to the width of 10 Sentinel-2 RGB pixels
    and intersection_area > 100 * (fixed_shared_buffer () * 2)
);

-- The constraints ensure that the data is NOT symmetric!
create
or replace table touching (
  patch_id text,
  l_lbl_19 lbl_19_type,
  r_lbl_19 lbl_19_type,
  primary key (patch_id, l_lbl_19, r_lbl_19),
  constraint no_same_labels check (l_lbl_19 <> r_lbl_19), -- implies also that they are different geoms!
  constraint ordered_labels check (
    array_value (l_lbl_19, r_lbl_19).list_sort () = array_value (l_lbl_19, r_lbl_19)
  )
);

comment on table touching is 'The table list all `touching` geometries.
The table is derived from the _fully_ 19-labeled BigEarthnet subset.
It contains the `patch_id` and the label of the first and second geometry
(`l_lbl_19` and `r_lbl_19`).
The table ONLY includes each touching pair ONCE, so if geom A and B touch each other
there will only be one row for A and B and not another one for B and A.
The table also only contains touching geometries of _different_ classes.
These properties are guaranteed via constraint checks.

The touching geometries were generated by:

1. Applying a buffer to all geometries
2. Calculating the shared area of the intersecting buffers
3. Dropping those that have a small shared area and those that are intersections
   of the same class (should only be caused by self-intersecting borders).

The buffering is done as we need some way of differenciating geometries that
only share a tiny border.
It is important to understand where the geometries are coming from for this stage and
how the geometries relate to the `pixel` data of the satellite imagery.
In the current version, we guarantee that the classification data/reference maps
are identical to the exported geometries -> The geometries are a _rasterized_
view of the _pure_ CLC maps. Otherwise there would be differences on a sub-pixel level
and pixels defined in the reference map could be different to the ones generated
from the CLC map.
With our _rasterized_ geometries, we have very _steppy_ boundaries
and with minor small buffer values, we get a lot of shared area due to the
larger boundary length.

To ensure that we do not cross over potential single pixel wide geometries,
the maximum buffer value is 5m.
The current value of 0.05 was mostly chosen as we want rather small values,
while ensuring that we do not loose any data due to precision issues.

Note: This step generates a lot of data.
';

insert into
  touching (
    with
      unique_lbls as (
        select
          patch_id,
          l_lbl_19,
          r_lbl_19
        from
          safe_touching_geom_pairs
          -- unique l/r_lbl_19
        group by
          patch_id,
          l_lbl_19,
          r_lbl_19
      ),
      unique_pairs as (
        select
          patch_id,
          array_value (l_lbl_19, r_lbl_19).list_sort () as pair
        from
          unique_lbls
        group by
          patch_id,
          pair -- insert unique pair only once
      )
    select
      patch_id,
      pair[1] as l_lbl_19,
      pair[2] as r_lbl_19
    from
      unique_pairs
    order by
      all
  );

create
or replace table class_areas as (
  select
    patch_id,
    lbl_19,
    sum(st_area (geom)) as total_class_area,
    (total_class_area / (1200 * 1200)).round (2) as relative_total_class_area,
    count(*) as num_geoms,
    list(st_area (geom) order by st_area (geom) desc) as area_geoms
  from
    bigearthnet_geoms_from_fully_labeled
  group by
    patch_id,
    lbl_19
);

comment on table class_areas is 'This table contains total area a given class covers
in sqm (`total_class_area`) per patch and how much relative area it covers rounded to two decimals (`relative_total_class_area`).
It only considers those patches that are fully labeled, similar to `touching`.
';
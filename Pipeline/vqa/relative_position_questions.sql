load spatial;

set
  variable clc_json = (
    select
      getenv ('DEVENV_ROOT') || '/vqa/hard_clc19.json'
  );

-- Similarity based on the CLC hierarchy, necessary for difficulty definition
create or replace temporary table similar_lbls_19 (
	lbl lbl_19_type not null,
	similar_lbl lbl_19_type not null,
	constraint lbl_not_identical_to_similar_lbl check (lbl <> similar_lbl),
	primary key (lbl, similar_lbl)
);

insert into similar_lbls_19 (
	with data as (
		select *
		from read_json(getvariable('clc_json'))
	), u as (
		unpivot data
		on *
		into name lbl value similar_lbls
	) select lbl, unnest(similar_lbls) as similar_lbl
	from u
	order by lbl, similar_lbl
);

with any_cte as (select * from similar_lbls_19) select * from non_zero_cte_check('similar_lbls_19 should not be empty!');

create or replace temporary table non_similar_lbls_19 (
	lbl lbl_19_type not null,
	non_similar_lbl lbl_19_type not null,
	constraint lbl_not_identical_to_non_similar_lbl check (lbl <> non_similar_lbl),
	primary key (lbl, non_similar_lbl)
);

-- Non-similar = all labels minus similar labels & itself
insert into non_similar_lbls_19 (
	with all_variants as (
		select distinct i1.lbl as lbl_left, i2.lbl as lbl_right
		from similar_lbls_19 i1, similar_lbls_19 i2
		where i1.lbl <> i2.lbl
	)
	select i1.lbl_left as lbl, i1.lbl_right as non_similar_lbl
	from all_variants i1
	where not exists (
		select 1
		from similar_lbls_19 sim
		where i1.lbl_left = sim.lbl and i1.lbl_right = sim.similar_lbl
	)
	order by all
);

with any_cte as (select * from non_similar_lbls_19) select * from non_zero_cte_check('non_similar_lbls_19 should not be empty!');

create or replace table out_relative_position_questions (
  patch_id text not null,
  lbl_19_origin lbl_19_type not null,
  lbl_19_target lbl_19_type not null,
  relative_position text not null check (relative_position in ['to the top-left', 'to the top', 'to the top-right', 'to the left', 'to the right', 'to the bottom-left', 'to the bottom', 'to the bottom-right'] ),
  difficulty text not null check (difficulty in ['easy', 'hard']),
  hard_similar_targets text[][] not null,
  hard_similar_origins text[][] not null,
);

create or replace temporary macro is_another_direction(direction_1, direction_2) as (
  case
    when direction_1 = direction_2 then false
    when direction_1 = 'to the top-left' and direction_2 not in ('to the top', 'to the left') then true
    when direction_1 = 'to the top' and direction_2 not in ('to the top-left', 'to the top-right') then true
    when direction_1 = 'to the top-right' and direction_2 not in ('to the top', 'to the right') then true
    when direction_1 = 'to the left' and direction_2 not in ('to the top-left', 'to the bottom-left') then true
    when direction_1 = 'to the right' and direction_2 not in ('to the top-right', 'to the bottom-right') then true
    when direction_1 = 'to the bottom-left' and direction_2 not in ('to the bottom', 'to the left') then true
    when direction_1 = 'to the bottom' and direction_2 not in ('to the bottom-left', 'to the bottom-right') then true
    when direction_1 = 'to the bottom-right' and direction_2 not in ('to the bottom', 'to the right') then true
    else false
  end
);

insert into out_relative_position_questions (
-- the class should only be present once in the patch to avoid ambiguity
  with
    geom_bounding_box_filtered as (
      select
        b.patch_id,
        b.lbl_19,
        st_extent (b.geom) as bounding_box
      from
        bigearthnet_geoms_from_fully_labeled b
        join class_areas ca on b.patch_id = ca.patch_id and b.lbl_19 = ca.lbl_19
      where
        ca.total_class_area > (0.0025 * total_patch_area())
        and ca.num_geoms = 1
    ),
    rel_pos as (
      select
        o.patch_id,
        o.lbl_19 as lbl_19_origin,
        t.lbl_19 as lbl_19_target,
        case
          when st_ymin (t.bounding_box) > st_ymax (o.bounding_box) then
            case
              when st_xmax (t.bounding_box) < st_xmin (o.bounding_box) then 'to the top-left'
              when st_xmin (t.bounding_box) > st_xmax (o.bounding_box) then 'to the top-right'
              else 'to the top'
            end
          when st_ymax (t.bounding_box) < st_ymin (o.bounding_box) then
            case
              when st_xmax (t.bounding_box) < st_xmin (o.bounding_box) then 'to the bottom-left'
              when st_xmin (t.bounding_box) > st_xmax (o.bounding_box) then 'to the bottom-right'
              else 'to the bottom'
            end
          when st_xmax (t.bounding_box) < st_xmin (o.bounding_box) then 'to the left'
          when st_xmin (t.bounding_box) > st_xmax (o.bounding_box) then 'to the right'
          else null
        end as relative_position
      from 
        geom_bounding_box_filtered o
        join geom_bounding_box_filtered t on o.patch_id = t.patch_id and o.lbl_19 != t.lbl_19
    )
select
    patch_id,
    lbl_19_origin,
    lbl_19_target,
    relative_position,
    case
      when array_length(hard_similar_targets) > 0 or array_length(hard_similar_origins) > 0 then 'hard'
      else 'easy'
    end as difficulty,
    hard_similar_targets,
    hard_similar_origins
  from (
    select
      rel_pos.patch_id,
      rel_pos.lbl_19_origin,
      rel_pos.lbl_19_target,
      rel_pos.relative_position,
      -- Collect all similar targets in different directions that make it hard
      coalesce(
        array_agg(
          [p2.lbl_19_target, p2.relative_position]
        ) filter (
          where 
            p2.lbl_19_origin = rel_pos.lbl_19_origin
            and p2.lbl_19_target != rel_pos.lbl_19_target
            and exists (
              select 1 from similar_lbls_19 sim 
              where rel_pos.lbl_19_target = sim.lbl and p2.lbl_19_target = sim.similar_lbl
            )
            and is_another_direction(rel_pos.relative_position, p2.relative_position)
        ),
        []
      ) as hard_similar_targets,
      -- Collect all similar origins in different directions that make it hard
      coalesce(
        array_agg(
          [p2.lbl_19_origin, p2.relative_position]
        ) filter (
          where 
            p2.lbl_19_target = rel_pos.lbl_19_target
            and p2.lbl_19_origin != rel_pos.lbl_19_origin
            and exists (
              select 1 from similar_lbls_19 sim 
              where rel_pos.lbl_19_origin = sim.lbl and p2.lbl_19_origin = sim.similar_lbl
            )
            and is_another_direction(rel_pos.relative_position, p2.relative_position)
        ),
        []
      ) as hard_similar_origins
    from
      rel_pos join rel_pos p2 on rel_pos.patch_id = p2.patch_id
    where rel_pos.relative_position is not null
    group by
      rel_pos.patch_id,
      rel_pos.lbl_19_origin,
      rel_pos.lbl_19_target,
      rel_pos.relative_position
  )
);
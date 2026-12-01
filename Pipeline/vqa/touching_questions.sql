.timer on
-- adjust if necessary
SET max_temp_directory_size = '1GB';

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


create or replace temporary table touching_questions_in_memory (
  patch_id text not null,
  l_lbl_19 lbl_19_type not null,
  r_lbl_19 lbl_19_type not null,
  difficulty text check (difficulty in ['easy', 'medium', 'hard']),
  answer text check (answer in ['yes', 'no'])
);

COMMENT ON TABLE touching_questions_in_memory IS 'This table contains touching-based questions and
answers for each pair of land cover classes for each patch. The difficulty for no-answered questions is based on
the similarity of the classes and the presence of similar classes in the patch. Only the no-answered questions
can be of different difficulty levels.
No-easy questions: Both classes are not present, or one class is present and no similar class to the other is present.
No-medium questions: Both classes are present but there is no similar class touching, or only one class is present and there is a similar class to the other present (touching or not).
No-hard questions: Both classes present and a similar class touching one of them, i.e. x_ touching y or y_ touching x.
';

-- Create all possible label-combinations and assign answer and difficulty step by step
insert into touching_questions_in_memory
  with patches_fully_labeled_no_snow_or_cloud as (
    select patch_id
    from bigearthnet_fully_labeled_patches
    where patch_id not in (select patch_id from snow_cloud_or_shadow_patches)
  )
  select
    patch_id,
    l1.lbl_19 as l_lbl_19,
    l2.lbl_19 as r_lbl_19,
    null as difficulty,
    null as answer
  from
    patches_fully_labeled_no_snow_or_cloud
    cross join classes_19 as l1
    cross join classes_19 as l2
  where
    l1.lbl_19 < l2.lbl_19 -- avoid duplicates and self-joins
  order by patch_id, l_lbl_19, r_lbl_19
;
-- table has number of patches * (19*18)/2 = number of patches * 171 rows

-- Add answers = yes and difficulty = easy (all yes questions are easy)
update touching_questions_in_memory h
set
  answer = 'yes', difficulty = 'easy'
from
  touching t
where
  h.patch_id = t.patch_id
  and ((h.l_lbl_19 = t.l_lbl_19 and h.r_lbl_19 = t.r_lbl_19) or (h.l_lbl_19 = t.r_lbl_19 and h.r_lbl_19 = t.l_lbl_19))
;

create or replace temporary table patch_classes as (
  select
    patch_id,
    array_agg(distinct lbl_19) as classes
  from
    class_areas
  group by
    patch_id
);

-- Add answers = no and difficulty = hard, if both classes appear in the patch and a similar class is touching (i.e. x' touching y or y' touching x)
with
  help as (
    select
      patch_id,
      l_lbl_19,
      r_lbl_19,
    from
      touching_questions_in_memory o join patch_classes c using (patch_id)
    where
      o.answer is null  -- not touching
      and list_has_all (c.classes, [o.l_lbl_19, o.r_lbl_19]) -- Both classes are present
      and ( -- there is a similar class to y touching x
        exists (
          select 1
          from similar_lbls_19 s, touching t
          where t.patch_id = o.patch_id
            and s.lbl = o.r_lbl_19  -- similar to y
            and ((t.l_lbl_19 = o.l_lbl_19 and t.r_lbl_19 = s.similar_lbl and t.r_lbl_19 <> o.r_lbl_19) or (t.r_lbl_19 = o.l_lbl_19 and t.l_lbl_19 = s.similar_lbl and t.l_lbl_19 <> o.r_lbl_19))
       )
       or -- there is a similar class to x touching y
       exists (
          select 1
          from similar_lbls_19 s, touching t
          where t.patch_id = o.patch_id
            and s.lbl = o.l_lbl_19 -- similar to x
            and ((t.l_lbl_19 = o.r_lbl_19 and t.r_lbl_19 = s.similar_lbl and t.r_lbl_19 <> o.l_lbl_19) or (t.r_lbl_19 = o.r_lbl_19 and t.l_lbl_19 = s.similar_lbl and t.l_lbl_19 <> o.l_lbl_19))            
       )
      )
  )
update touching_questions_in_memory h
set
  answer = 'no',
  difficulty = 'hard'
from
  help
where
  h.patch_id = help.patch_id and
  h.l_lbl_19 = help.l_lbl_19 and
  h.r_lbl_19 = help.r_lbl_19
;

-- Add answers = no and difficulty = easy
-- if only one of the classes is present and no similar class is present
-- OR if both classes are not present
with
  help as (
    select
      patch_id,
      l_lbl_19,
      r_lbl_19,
    from
      touching_questions_in_memory o join patch_classes c using (patch_id)
    where
      not list_has_any (c.classes, [o.l_lbl_19, o.r_lbl_19]) -- bot classes are not present
      and o.answer is null  -- not touching, not hard
  )
update touching_questions_in_memory h
set
  answer = 'no',
  difficulty = 'easy'
from
  help
where
  h.patch_id = help.patch_id and
  h.l_lbl_19 = help.l_lbl_19 and
  h.r_lbl_19 = help.r_lbl_19
;

with
  help as (
    select
      patch_id,
      l_lbl_19,
      r_lbl_19,
    from
      touching_questions_in_memory o join patch_classes c using (patch_id)
    where
    -- one class is present and no similar class to the other is present
      (o.l_lbl_19 in c.classes and o.r_lbl_19 not in c.classes and not exists (select 1 from similar_lbls_19 s where s.lbl = o.r_lbl_19 and s.similar_lbl in c.classes and s.similar_lbl <> o.l_lbl_19))
      or
      (o.r_lbl_19 in c.classes and o.l_lbl_19 not in c.classes and not exists (select 1 from similar_lbls_19 s where s.lbl = o.l_lbl_19 and s.similar_lbl in c.classes and s.similar_lbl <> o.r_lbl_19))
      and o.answer is null  -- not touching, not hard
  )
update touching_questions_in_memory h
set
  answer = 'no',
  difficulty = 'easy'
from
  help
where
  h.patch_id = help.patch_id and
  h.l_lbl_19 = help.l_lbl_19 and
  h.r_lbl_19 = help.r_lbl_19
;

-- Add answers = no and difficulty = medium,
-- if only one of x or y appears in the patch and a similar class to the other is present (touching or not)
-- or if both x and y are present and there is no similar class x' touching y or y' touching x
update touching_questions_in_memory h
set
  answer = 'no',
  difficulty = 'medium'
where
  h.answer is null -- not touching, not hard, not easy -> must be medium
;

-- Create permanent table and insert all data from temporary table
create or replace table out_touching_questions as
select * from touching_questions_in_memory;
-- Smart nursery Bluetooth/RFID tracking schema for Supabase/Postgres
-- Apply this in the Supabase SQL editor or as a migration.

begin;

create extension if not exists pgcrypto;

-- Helper functions for RLS
create or replace function public.current_profile_nursery_id()
returns uuid
language sql
stable
as $$
  select nursery_id
  from public.profiles
  where id = auth.uid()
$$;

create or replace function public.current_profile_role()
returns text
language sql
stable
as $$
  select role
  from public.profiles
  where id = auth.uid()
$$;

create or replace function public.can_manage_nursery(target_nursery_id uuid)
returns boolean
language sql
stable
as $$
  select exists (
    select 1
    from public.profiles
    where id = auth.uid()
      and nursery_id = target_nursery_id
      and role in ('nursery_owner', 'manager', 'super_admin')
  );
$$;

create or replace function public.can_access_nursery(target_nursery_id uuid)
returns boolean
language sql
stable
as $$
  select auth.uid() is not null
    and (
      exists (
        select 1
        from public.profiles
        where id = auth.uid()
          and nursery_id = target_nursery_id
      )
      or public.current_profile_role() = 'super_admin'
    );
$$;

-- Plants: permanent RFID mapping fields
alter table public.plants
  add column if not exists rfid_tag text,
  add column if not exists linked_at timestamptz,
  add column if not exists linked_by_worker_id uuid;

do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'plants_rfid_tag_unique'
  ) then
    alter table public.plants
      add constraint plants_rfid_tag_unique unique (rfid_tag);
  end if;
end $$;

create index if not exists idx_plants_nursery_rfid_tag on public.plants (nursery_id, rfid_tag);
create index if not exists idx_plants_nursery_plant_code on public.plants (nursery_id, plant_code);

do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'plants_linked_by_worker_fk'
  ) then
    alter table public.plants
      add constraint plants_linked_by_worker_fk
      foreign key (linked_by_worker_id) references public.workers(id);
  end if;
end $$;

-- Bluetooth entry machines
create table if not exists public.machines (
  id uuid primary key default gen_random_uuid(),
  nursery_id uuid not null references public.nurseries(id) on delete cascade,
  machine_id text not null,
  bluetooth_id text not null,
  name text,
  status text not null default 'offline' check (status in ('online', 'offline', 'maintenance', 'paired')),
  last_seen_at timestamptz,
  created_at timestamptz not null default now(),
  updated_at timestamptz not null default now(),
  unique (nursery_id, machine_id),
  unique (nursery_id, bluetooth_id)
);

create index if not exists idx_machines_nursery_id on public.machines (nursery_id);
create index if not exists idx_machines_status on public.machines (nursery_id, status);

-- Append-only worker actions
create table if not exists public.actions (
  id uuid primary key default gen_random_uuid(),
  action_id text generated always as ('ACT-' || upper(substr(replace(id::text, '-', ''), 1, 12))) stored,
  plant_id uuid not null references public.plants(id) on delete restrict,
  nursery_id uuid not null references public.nurseries(id) on delete cascade,
  worker_id uuid not null references public.workers(id) on delete restrict,
  machine_id text not null,
  action_type text not null check (
    action_type in (
      'watering',
      'fertilizing',
      'pruning',
      'inspection',
      'disease_treatment',
      'grafting',
      'custom'
    )
  ),
  timestamp timestamptz not null default now(),
  metadata jsonb not null default '{}'::jsonb,
  created_at timestamptz not null default now()
);

create index if not exists idx_actions_machine_timestamp on public.actions (machine_id, timestamp desc);
create index if not exists idx_actions_action_type on public.actions (nursery_id, action_type, timestamp desc);
create index if not exists idx_actions_metadata_gin on public.actions using gin (metadata);

-- Foreign key constraint for machines relationship
do $$
begin
  if not exists (
    select 1
    from pg_constraint
    where conname = 'actions_machine_fk'
  ) then
    alter table public.actions
      add constraint actions_machine_fk
      foreign key (machine_id, nursery_id)
      references public.machines(machine_id, nursery_id)
      on delete restrict;
  end if;
end $$;

-- Dedicated graft lineage table
create table if not exists public.plant_grafts (
  id uuid primary key default gen_random_uuid(),
  action_id uuid not null unique references public.actions(id) on delete cascade,
  nursery_id uuid not null references public.nurseries(id) on delete cascade,
  plant_id uuid not null references public.plants(id) on delete restrict,
  parent_plant_id uuid not null references public.plants(id) on delete restrict,
  donor_plant_id uuid not null references public.plants(id) on delete restrict,
  graft_method text,
  graft_type text,
  union_status text not null default 'pending' check (union_status in ('pending', 'successful', 'failed')),
  notes text,
  created_at timestamptz not null default now(),
  check (parent_plant_id <> donor_plant_id)
);

create index if not exists idx_plant_grafts_nursery on public.plant_grafts (nursery_id, created_at desc);
create index if not exists idx_plant_grafts_plant on public.plant_grafts (plant_id, created_at desc);

-- Touch updated_at for machines
create or replace function public.set_updated_at()
returns trigger
language plpgsql
as $$
begin
  new.updated_at = now();
  return new;
end;
$$;

drop trigger if exists trg_machines_set_updated_at on public.machines;
create trigger trg_machines_set_updated_at
before update on public.machines
for each row
execute function public.set_updated_at();

-- Permanent RFID mapping: once set, it cannot be changed or cleared
create or replace function public.enforce_permanent_rfid_mapping()
returns trigger
language plpgsql
as $$
begin
  if tg_op = 'UPDATE' then
    if old.rfid_tag is not null and new.rfid_tag is distinct from old.rfid_tag then
      raise exception 'RFID mapping is permanent and cannot be changed for plant %', old.id;
    end if;

    if old.rfid_tag is not null and new.rfid_tag is null then
      raise exception 'RFID mapping cannot be removed for plant %', old.id;
    end if;

    if old.nfc_uid is not null and new.nfc_uid is distinct from old.nfc_uid then
      raise exception 'NFC/RFID mapping is permanent and cannot be changed for plant %', old.id;
    end if;

    if old.nfc_uid is not null and new.nfc_uid is null then
      raise exception 'NFC/RFID mapping cannot be removed for plant %', old.id;
    end if;
  end if;

  if new.rfid_tag is not null and new.nfc_uid is null then
    new.nfc_uid = new.rfid_tag;
  end if;

  if new.rfid_tag is null and new.nfc_uid is not null then
    new.rfid_tag = new.nfc_uid;
  end if;

  return new;
end;
$$;

drop trigger if exists trg_plants_permanent_rfid on public.plants;
create trigger trg_plants_permanent_rfid
before insert or update on public.plants
for each row
execute function public.enforce_permanent_rfid_mapping();

-- Validate same nursery for worker/plant/machine and graft payload
create or replace function public.validate_action_integrity()
returns trigger
language plpgsql
as $$
declare
  plant_nursery_id uuid;
  worker_nursery_id uuid;
  machine_nursery_id uuid;
  graft_parent_id uuid;
  graft_donor_id uuid;
  parent_nursery_id uuid;
  donor_nursery_id uuid;
begin
  select nursery_id into plant_nursery_id
  from public.plants
  where id = new.plant_id;

  if plant_nursery_id is null then
    raise exception 'Plant % not found', new.plant_id;
  end if;

  select nursery_id into worker_nursery_id
  from public.workers
  where id = new.worker_id;

  if worker_nursery_id is null then
    raise exception 'Worker % not found', new.worker_id;
  end if;

  select nursery_id into machine_nursery_id
  from public.machines
  where machine_id = new.machine_id
    and nursery_id = new.nursery_id;

  if machine_nursery_id is null then
    raise exception 'Machine % is not registered for nursery %', new.machine_id, new.nursery_id;
  end if;

  if plant_nursery_id <> new.nursery_id then
    raise exception 'Plant nursery mismatch for action %', new.id;
  end if;

  if worker_nursery_id <> new.nursery_id then
    raise exception 'Worker nursery mismatch for action %', new.id;
  end if;

  if machine_nursery_id <> new.nursery_id then
    raise exception 'Machine nursery mismatch for action %', new.id;
  end if;

  if new.action_type = 'grafting' then
    graft_parent_id := nullif(new.metadata #>> '{graft,parentPlantId}', '')::uuid;
    graft_donor_id := nullif(new.metadata #>> '{graft,donorPlantId}', '')::uuid;

    if graft_parent_id is null or graft_donor_id is null then
      raise exception 'Grafting actions require parentPlantId and donorPlantId in metadata.graft';
    end if;

    if graft_parent_id = graft_donor_id then
      raise exception 'Grafting parent and donor plant IDs must be different';
    end if;

    select nursery_id into parent_nursery_id
    from public.plants
    where id = graft_parent_id;

    select nursery_id into donor_nursery_id
    from public.plants
    where id = graft_donor_id;

    if parent_nursery_id <> new.nursery_id or donor_nursery_id <> new.nursery_id then
      raise exception 'Grafting lineage plants must belong to the same nursery';
    end if;
  end if;

  return new;
end;
$$;

drop trigger if exists trg_actions_validate on public.actions;
create trigger trg_actions_validate
before insert on public.actions
for each row
execute function public.validate_action_integrity();

-- Append-only protection for actions
create or replace function public.prevent_action_mutation()
returns trigger
language plpgsql
as $$
begin
  raise exception 'Actions are append-only and cannot be updated or deleted';
end;
$$;

drop trigger if exists trg_actions_no_update on public.actions;
create trigger trg_actions_no_update
before update on public.actions
for each row
execute function public.prevent_action_mutation();

drop trigger if exists trg_actions_no_delete on public.actions;
create trigger trg_actions_no_delete
before delete on public.actions
for each row
execute function public.prevent_action_mutation();

-- Persist graft lineage automatically from graft actions
create or replace function public.capture_graft_lineage()
returns trigger
language plpgsql
as $$
begin
  if new.action_type = 'grafting' then
    insert into public.plant_grafts (
      action_id,
      nursery_id,
      plant_id,
      parent_plant_id,
      donor_plant_id,
      graft_method,
      graft_type,
      union_status,
      notes
    )
    values (
      new.id,
      new.nursery_id,
      new.plant_id,
      (new.metadata #>> '{graft,parentPlantId}')::uuid,
      (new.metadata #>> '{graft,donorPlantId}')::uuid,
      new.metadata #>> '{graft,graftMethod}',
      new.metadata #>> '{graft,graftType}',
      coalesce(new.metadata #>> '{graft,unionStatus}', 'pending'),
      new.metadata #>> '{graft,notes}'
    )
    on conflict (action_id) do nothing;
  end if;

  return new;
end;
$$;

drop trigger if exists trg_actions_capture_graft on public.actions;
create trigger trg_actions_capture_graft
after insert on public.actions
for each row
execute function public.capture_graft_lineage();

-- RLS
alter table public.machines enable row level security;
alter table public.actions enable row level security;
alter table public.plant_grafts enable row level security;

alter table public.machines force row level security;
alter table public.actions force row level security;
alter table public.plant_grafts force row level security;

drop policy if exists "machines_select_same_nursery" on public.machines;
create policy "machines_select_same_nursery"
on public.machines
for select
to authenticated
using (public.can_access_nursery(nursery_id));

drop policy if exists "machines_insert_same_nursery" on public.machines;
create policy "machines_insert_same_nursery"
on public.machines
for insert
to authenticated
with check (public.can_access_nursery(nursery_id));

drop policy if exists "machines_manage_by_owner_or_manager" on public.machines;
drop policy if exists "machines_update_by_owner_or_manager" on public.machines;
create policy "machines_update_by_owner_or_manager"
on public.machines
for update
to authenticated
using (public.can_manage_nursery(nursery_id))
with check (public.can_manage_nursery(nursery_id));

drop policy if exists "actions_select_same_nursery" on public.actions;
create policy "actions_select_same_nursery"
on public.actions
for select
to authenticated
using (public.can_access_nursery(nursery_id));

drop policy if exists "actions_insert_worker_same_nursery" on public.actions;
create policy "actions_insert_worker_same_nursery"
on public.actions
for insert
to authenticated
with check (
  auth.uid() is not null
  and
  public.can_access_nursery(nursery_id)
  and exists (
    select 1
    from public.workers w
    where w.id = actions.worker_id
      and w.user_id = auth.uid()
      and w.nursery_id = actions.nursery_id
  )
);

drop policy if exists "plant_grafts_select_same_nursery" on public.plant_grafts;
create policy "plant_grafts_select_same_nursery"
on public.plant_grafts
for select
to authenticated
using (public.can_access_nursery(nursery_id));

drop policy if exists "plant_grafts_insert_by_manager" on public.plant_grafts;
create policy "plant_grafts_insert_by_manager"
on public.plant_grafts
for insert
to authenticated
with check (public.can_manage_nursery(nursery_id));

-- Helpful owner-facing realtime view
create or replace view public.owner_action_feed as
select
  a.id,
  a.action_id,
  a.nursery_id,
  a.plant_id,
  p.plant_code,
  p.variety_name,
  a.worker_id,
  w.full_name as worker_name,
  a.machine_id,
  m.name as machine_name,
  a.action_type,
  a.timestamp,
  a.metadata
from public.actions a
join public.plants p on p.id = a.plant_id
join public.workers w on w.id = a.worker_id
join public.machines m on m.machine_id = a.machine_id and m.nursery_id = a.nursery_id;

alter view public.owner_action_feed set (security_invoker = true);

revoke all on table public.machines from public, anon;
revoke all on table public.actions from public, anon;
revoke all on table public.plant_grafts from public, anon;
revoke all on public.owner_action_feed from public, anon;

grant select, insert, update, delete on table public.machines to authenticated;
grant select, insert on table public.actions to authenticated;
grant select, insert on table public.plant_grafts to authenticated;
grant select on public.owner_action_feed to authenticated;

commit;

-- Optional backfill for old NFC data:
-- update public.plants
-- set rfid_tag = nfc_uid
-- where rfid_tag is null and nfc_uid is not null;

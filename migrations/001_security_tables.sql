-- PlantIQ Enterprise Security Database Migrations
-- Phase 1: Authentication, RBAC, and Audit Logging

-- 1. Create Roles Table (RBAC)
CREATE TABLE IF NOT EXISTS public.roles (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    name VARCHAR(50) UNIQUE NOT NULL,
    description TEXT,
    created_at TIMESTAMPTZ DEFAULT NOW(),
    updated_at TIMESTAMPTZ DEFAULT NOW()
);

-- Insert default roles
INSERT INTO public.roles (name, description) VALUES
    ('super_admin', 'Full system access across all tenants'),
    ('platform_admin', 'System administration but cannot manage super admins'),
    ('nursery_owner', 'Full access to their specific nursery'),
    ('manager', 'Operational access to specific nursery'),
    ('worker', 'Limited access to specific tasks/zones'),
    ('viewer', 'Read-only access to nursery data'),
    ('auditor', 'Read-only access to data and audit logs')
ON CONFLICT (name) DO NOTHING;

-- 2. Update Profiles Table with Nursery ID and Role
ALTER TABLE public.profiles ADD COLUMN IF NOT EXISTS nursery_id UUID REFERENCES public.nurseries(id) ON DELETE SET NULL;
ALTER TABLE public.profiles ADD COLUMN IF NOT EXISTS role_id UUID REFERENCES public.roles(id) ON DELETE SET NULL;
ALTER TABLE public.profiles ADD COLUMN IF NOT EXISTS role VARCHAR(50) DEFAULT 'worker'; -- De-normalized for fast JWT checking

-- 3. Create Audit Logs Table
CREATE TABLE IF NOT EXISTS public.audit_logs (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    user_id UUID REFERENCES public.profiles(id) ON DELETE SET NULL,
    nursery_id UUID REFERENCES public.nurseries(id) ON DELETE CASCADE,
    action VARCHAR(100) NOT NULL,
    resource_type VARCHAR(100) NOT NULL,
    resource_id VARCHAR(255),
    details JSONB,
    risk_score INTEGER DEFAULT 0,
    ip_address INET,
    user_agent TEXT,
    request_id VARCHAR(255)
);

-- Index for fast audit querying
CREATE INDEX IF NOT EXISTS idx_audit_nursery ON public.audit_logs(nursery_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_audit_user ON public.audit_logs(user_id, timestamp DESC);
CREATE INDEX IF NOT EXISTS idx_audit_action ON public.audit_logs(action);

-- 4. Create Threat Events Table
CREATE TABLE IF NOT EXISTS public.threat_events (
    id UUID PRIMARY KEY DEFAULT uuid_generate_v4(),
    timestamp TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    ip_address INET NOT NULL,
    threat_type VARCHAR(100) NOT NULL,
    severity VARCHAR(20) NOT NULL,
    details JSONB,
    resolved BOOLEAN DEFAULT FALSE,
    resolved_at TIMESTAMPTZ,
    resolved_by UUID REFERENCES public.profiles(id) ON DELETE SET NULL
);

CREATE INDEX IF NOT EXISTS idx_threat_ip ON public.threat_events(ip_address, timestamp DESC);

-- 5. Enable Row-Level Security (RLS) on core tables

-- Enable RLS
ALTER TABLE public.nurseries ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.profiles ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.audit_logs ENABLE ROW LEVEL SECURITY;
ALTER TABLE public.threat_events ENABLE ROW LEVEL SECURITY;

-- 6. RLS Policies

-- Nurseries: Super admin sees all, owners/workers see their own
CREATE POLICY "Nurseries Isolation" ON public.nurseries
    AS RESTRICTIVE FOR SELECT
    USING (
        id = (SELECT nursery_id FROM public.profiles WHERE id = auth.uid())
        OR 
        'super_admin' = (SELECT role FROM public.profiles WHERE id = auth.uid())
        OR 
        'platform_admin' = (SELECT role FROM public.profiles WHERE id = auth.uid())
    );

-- Profiles: Super admin sees all, users see their own nursery users
CREATE POLICY "Profiles Isolation" ON public.profiles
    AS RESTRICTIVE FOR SELECT
    USING (
        nursery_id = (SELECT nursery_id FROM public.profiles WHERE id = auth.uid())
        OR 
        'super_admin' = (SELECT role FROM public.profiles WHERE id = auth.uid())
        OR 
        'platform_admin' = (SELECT role FROM public.profiles WHERE id = auth.uid())
    );

-- Audit Logs: Only auditors, owners, and admins can read
CREATE POLICY "Audit Read Access" ON public.audit_logs
    AS RESTRICTIVE FOR SELECT
    USING (
        (nursery_id = (SELECT nursery_id FROM public.profiles WHERE id = auth.uid()) 
         AND (SELECT role FROM public.profiles WHERE id = auth.uid()) IN ('nursery_owner', 'auditor'))
        OR 
        'super_admin' = (SELECT role FROM public.profiles WHERE id = auth.uid())
        OR 
        'platform_admin' = (SELECT role FROM public.profiles WHERE id = auth.uid())
    );

-- Audit writes are usually done via the Service Role key to bypass RLS entirely.

-- PlantIQ Contact Form Submissions
-- Stores public contact/demo/sales inquiries and restricts read/manage access to super_admin.

CREATE TABLE IF NOT EXISTS public.contact_submissions (
    id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
    full_name TEXT NOT NULL,
    email TEXT NOT NULL,
    nursery_name TEXT,
    inquiry_type TEXT NOT NULL DEFAULT 'demo',
    message TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'new' CHECK (status IN ('new', 'reviewed', 'resolved')),
    created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_contact_submissions_status_created
    ON public.contact_submissions (status, created_at DESC);

ALTER TABLE public.contact_submissions ENABLE ROW LEVEL SECURITY;

DROP POLICY IF EXISTS contact_submissions_public_insert ON public.contact_submissions;
CREATE POLICY contact_submissions_public_insert
    ON public.contact_submissions
    FOR INSERT
    TO anon, authenticated
    WITH CHECK (status = 'new');

DROP POLICY IF EXISTS contact_submissions_admin_all ON public.contact_submissions;
CREATE POLICY contact_submissions_admin_all
    ON public.contact_submissions
    FOR ALL
    TO authenticated
    USING (
        EXISTS (
            SELECT 1
            FROM public.profiles p
            WHERE p.id = auth.uid()
              AND p.role = 'super_admin'
        )
    )
    WITH CHECK (
        EXISTS (
            SELECT 1
            FROM public.profiles p
            WHERE p.id = auth.uid()
              AND p.role = 'super_admin'
        )
    );

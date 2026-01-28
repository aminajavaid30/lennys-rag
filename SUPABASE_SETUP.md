# Supabase Setup Guide for Lenny's RAG

This guide explains how to set up Supabase for the RAG pipeline.

## Prerequisites

1. Supabase account (free tier available at https://supabase.com)
2. Created a new Supabase project

## Step 1: Create Tables

In the Supabase SQL editor, run the following SQL commands:

### Create embeddings table with pgvector extension

```sql
-- Enable pgvector extension
create extension if not exists vector;

-- Create interview_embeddings table
create table interview_embeddings (
  id bigserial primary key,
  content text not null,
  embedding vector(1536) not null,
  source_file text,
  speaker text,
  content_timestamp text,
  chunk_index integer,
  metadata jsonb,
  created_at timestamp with time zone default now()
);

-- Create index for faster similarity search
create index on interview_embeddings using ivfflat (embedding vector_cosine_ops)
with (lists = 100);

-- Grant permissions
grant select on interview_embeddings to anon, authenticated;
grant insert on interview_embeddings to anon, authenticated;
grant update on interview_embeddings to anon, authenticated;
grant delete on interview_embeddings to anon, authenticated;
```

### Create conversations table

```sql
create table conversations (
  id bigserial primary key,
  session_id uuid not null,
  role text not null,
  content text not null,
  metadata jsonb,
  created_at timestamp with time zone default now()
);

-- Create index on session_id for faster queries
create index on conversations(session_id);

-- Grant permissions
grant select on conversations to anon, authenticated;
grant insert on conversations to anon, authenticated;
grant update on conversations to anon, authenticated;
grant delete on conversations to anon, authenticated;
```

## Step 3: Configure Row-Level Security (RLS) for Production

RLS is critical for production to ensure data isolation and security.

### Enable RLS on tables

```sql
-- Enable RLS on interview_embeddings table
alter table interview_embeddings enable row level security;

-- Enable RLS on conversations table
alter table conversations enable row level security;
```

### Create RLS policies for interview_embeddings

```sql
-- Allow authenticated users to read all embeddings (read-only)
create policy "Allow authenticated users to read embeddings"
  on interview_embeddings
  for select
  using (true);

-- Allow authenticated service role to insert embeddings (admin ingestion)
create policy "Allow service role to insert embeddings"
on interview_embeddings
for insert
with check (auth.role() = 'service_role');

-- Allow service role to update/delete for maintenance
create policy "Allow service role to update embeddings"
on interview_embeddings
for update
using (auth.role() = 'service_role')
with check (auth.role() = 'service_role');

create policy "Allow service role to delete embeddings"
on interview_embeddings
for delete
using (auth.role() = 'service_role');

-- Deny anonymous access to embeddings (if applicable)
-- If you want to allow anonymous reads, use this instead:
-- create policy "Allow public read access to embeddings"
--   on interview_embeddings
--   for select
--   using (true);
```

### Create RLS policies for conversations

```sql
-- Allow users to read their own conversation sessions
create policy "Allow users to read their own conversations"
  on conversations
  for select
  using (
    -- In production, link session_id to auth.uid()
    -- For now, sessions are identified by UUID (implement your own ownership logic)
    true
  );

-- Allow users to insert their own conversation messages
create policy "Allow users to insert conversation messages"
  on conversations
  for insert
  with check (true);

-- Allow users to update their own conversation messages
create policy "Allow users to update their own conversation messages"
  on conversations
  for update
  using (true);

-- Allow users to delete their own conversations
create policy "Allow users to delete their own conversations"
  on conversations
  for delete
  using (true);

-- Optional: Service role can manage all conversations for maintenance
create policy "Allow service role to manage all conversations"
  on conversations
  for all
  using (auth.role() = 'service_role');
```

### Production RLS Best Practices

For production deployment, consider this enhanced RLS setup:

```sql
-- Add user_id column to conversations for ownership
alter table conversations add column user_id uuid default auth.uid();

-- Updated policy for conversations with user ownership
create policy "Users can only access their own conversations"
  on conversations
  for all
  using (auth.uid() = user_id or auth.role() = 'service_role');
```

## Step 4: Configure RLS on JWT tokens (Optional)

For API-based access, configure custom JWT claims:

```sql
-- Create a custom claim in JWT for session tracking
-- In your application, validate session_id matches authenticated user

-- Example: When creating a session, store the authenticated user:
-- insert into conversations (session_id, user_id, role, content)
-- values (gen_random_uuid(), auth.uid(), 'system', 'Session started')
```

## Step 5: Create RPC Function for Similarity Search

In the SQL editor, create the match function:

```sql
create or replace function match_interview_embeddings(
  query_embedding vector(1536),
  match_count int default 5,
  match_threshold float default 0.5
)
returns table (
  id bigint,
  content text,
  source_file text,
  speaker text,
  content_timestamp text,
  chunk_index int,
  similarity float
) language sql stable as $$
  select
    interview_embeddings.id,
    interview_embeddings.content,
    interview_embeddings.source_file,
    interview_embeddings.speaker,
    interview_embeddings.content_timestamp,
    interview_embeddings.chunk_index,
    1 - (interview_embeddings.embedding <=> query_embedding) as similarity
  from interview_embeddings
  where 1 - (interview_embeddings.embedding <=> query_embedding) > match_threshold
  order by interview_embeddings.embedding <=> query_embedding
  limit match_count;
$$;
```

## Step 3: Get API Credentials

1. Go to Supabase Dashboard
2. Navigate to Project Settings → API
3. Copy:
   - `Project URL` → Set as `SUPABASE_URL`
   - `anon public` key → Set as `SUPABASE_KEY`

## Step 4: Configure Environment Variables

Create a `.env` file in the project root:

```
OPENAI_API_KEY=your-openai-api-key
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_KEY=your-anon-public-key
```

## Step 5: Test Connection

Run:

```bash
python -c "from src.backend.vector_db import SupabaseVectorDB; db = SupabaseVectorDB(); print('✅ Connected to Supabase')"
```

## Troubleshooting

### pgvector extension not available
- Ensure you're using Supabase (free tier supports pgvector)
- Check if extension is enabled: `select * from pg_extension where extname = 'vector'`

### Permission denied errors
- Verify RLS policies are set correctly in Supabase Dashboard
- Check that the anon key has appropriate permissions

### Connection timeout
- Verify `SUPABASE_URL` and `SUPABASE_KEY` are correct
- Check internet connectivity
- Ensure Supabase project is active

## Performance Tips

1. **Indexes**: The embeddings table has an IVFFlat index for faster similarity search
2. **Batch Operations**: Insert embeddings in batches of 100+ for better performance
3. **Cleanup**: Regularly archive old conversations to keep queries fast
4. **Monitoring**: Use Supabase Dashboard to monitor query performance

## Cost Considerations

- **Free Tier**: Up to 500MB storage (sufficient for ~200k embeddings)
- **Embeddings Size**: Each embedding (1536 dimensions) ≈ 6KB storage
- **API Calls**: Pay per-request pricing for larger usage

## Next Steps

1. Run ingestion: `python src/backend/main.py ingest`
2. Start interactive session: `python src/backend/main.py interactive`
3. Check [Config](config.py) for customization options

## Security Best Practices

### For Production

1. **RLS Enforcement**: Always enable RLS on both tables
   - Interview embeddings: Read-only for users, write-only for service role
   - Conversations: User-scoped (link to auth.uid())

2. **API Key Management**:
   - Never commit `.env` file
   - Use separate keys for different environments
   - Rotate keys regularly
   - Service role key should only be used server-side

3. **Input Validation**:
   - Use `InputValidator` class (see validation.py)
   - Sanitize all user inputs before storage
   - Validate query length, content patterns
   - Check for SQL/script injection

4. **Rate Limiting**:
   - Implement per-user rate limiting
   - Use `RateLimiter` class for basic rate control
   - Set OpenAI API limits in organization settings

5. **Monitoring & Logging**:
   - Log all queries and responses
   - Monitor unusual access patterns
   - Set up alerts for suspicious activity
   - Archive old conversation data

6. **Data Retention**:
   - Define retention policies for conversations
   - Regularly clean up old sessions
   - Implement data export/deletion for user privacy

7. **Encryption**:
   - Use HTTPS for all connections (enforced by Supabase)
   - Consider encrypting sensitive metadata
   - Use TLS for database connections

### Testing RLS Policies

```sql
-- Test with authenticated user
set request.jwt.claim.sub = 'user-id-here';

-- Test with anon role
set role anon;

-- Reset
set role authenticated;
```

### Environment-Specific Configuration

**Development:**
- RLS can be less strict
- Use `anon` key for broader testing
- Enable all query patterns for debugging

**Staging:**
- Enable RLS policies
- Use authenticated key
- Test rate limiting

**Production:**
- Strict RLS policies (read-only for users)
- Service role for admin operations only
- Rate limiting enabled
- All input validation active
- Monitoring and alerting enabled

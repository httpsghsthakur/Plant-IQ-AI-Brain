
# 🌱 PlantIQ 

**The Next-Generation AI-Powered Nursery Management Platform**

</div>

Welcome to **PlantIQ**—an enterprise-grade, intelligent nursery management ecosystem. PlantIQ brings together multi-tenant operations, robust role-based access control (RBAC), and a sophisticated "AI Brain" to provide real-time predictive insights, environmental optimization, and actionable recommendations for plant care.

---

## ✨ Key Features

- **🧠 Advanced AI Brain**: Powered by specialized machine learning models designed to optimize environmental conditions and operational workflows.
- **💬 AI Advisor Chatbot**: An integrated, intelligent assistant providing immediate, actionable insights for your nursery operations.
- **🏢 Multi-Tenant Nursery Management**: Securely manage multiple nurseries with isolated data, synchronized worker inputs, and comprehensive owner dashboards.
- **🔐 Robust Security & RBAC**: Granular role-based access controls and seamless Supabase integration to ensure your data is always safe and correctly scoped.
- **📊 Real-Time Analytics**: Live synchronization between field workers and the administrative dashboard, keeping you updated on the spot.

## 🛠 Tech Stack

- **Frontend**: React, TypeScript, Vite
- **Backend & Database**: Node.js, Express, Supabase (PostgreSQL, RLS policies)
- **AI Integration**: Custom ML models integrated via FastAPI / robust data pipelines
- **Styling**: Tailwind CSS for a premium, responsive, and dynamic UI

## 🚀 Getting Started

Follow these steps to set up PlantIQ on your local machine for development.

### Prerequisites

- [Node.js](https://nodejs.org/) (v18 or higher recommended)
- A [Supabase](https://supabase.com/) account for database services

### Installation

1. **Install dependencies:**
   ```bash
   npm install
   ```

2. **Set up environment variables:**
   Create a `.env.local` file in the root directory based on `.env.example`:
   *Make sure to fill in your Supabase URL and Anon Key in the `.env.local` file.*

3. **Run the development server:**
   ```bash
   npm run dev
   ```

4. **Open your browser:**
   Navigate to the local URL provided by Vite (usually `http://localhost:5173`) to view the application.

## 🔒 Production Security Notes

When deploying to production, ensure the following configurations are set:

- **App Origin**: Set `APP_ORIGIN=https://plantiq.ktwr.in`
- **Allowed Origins & Hosts**: 
  - `ALLOWED_ORIGINS=https://plantiq.ktwr.in,https://www.plantiq.ktwr.in`
  - `ALLOWED_HOSTS=plantiq.ktwr.in,www.plantiq.ktwr.in`
- **Supabase Auth Redirects**: Keep Supabase redirect URLs limited specifically to your production domain(s) to prevent unauthorized redirects.
- **HTTPS Enforcement**: Always enforce HTTPS at the reverse proxy or load balancer level.

---

<div align="center">
Built with 💚 by the PlantIQ Team.
</div>

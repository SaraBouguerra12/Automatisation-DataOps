# Moderation Studio

**A modern web interface for multimodal content moderation, review management, and AI model monitoring.**

Moderation Studio is the frontend application of a multimodal content moderation platform designed to analyze potentially harmful content combining text and images.

The application provides an interface for submitting content for moderation, reviewing prediction results, managing human annotations, exploring moderation history, and monitoring model performance.

It communicates with a backend API built with **FastAPI**, which handles model inference, moderation workflows, data storage, and monitoring operations.

---

## 1. Features

### Dashboard
- Overview of moderation activity.
- Key platform indicators and statistics.
- Backend connectivity status.
- Access to the main application modules.

### Multimodal Moderation
- Submit text content for analysis.
- Upload images for moderation.
- Support for combined text and image inputs.
- Display AI prediction results and confidence scores.
- Present moderation decisions based on the configured classification threshold.

### Review Management
- Explore moderation analyses requiring human review.
- Validate or reject moderation results.
- Request additional verification.
- Add human annotations independently of the moderation decision.
- Record the ground-truth class:
  - `0`: Non-hateful
  - `1`: Hateful
- Display existing annotations and review information.

### Moderation History
- Browse previous moderation analyses.
- Consult prediction results and decisions.
- Review analysis details and associated metadata.

### Monitoring and Model Evaluation
- Access model performance indicators.
- Monitor prediction and review activity.
- Explore evaluation metrics when ground-truth annotations are available.
- Support model monitoring and operational analysis through backend-provided data.

### Application Settings
- Access application configuration.
- Monitor backend availability.
- Manage interface-related settings.

---

## 2. Technology Stack

| Technology | Purpose |
|---|---|
| React | User interface development |
| TypeScript | Type-safe application development |
| TanStack Start | Application framework |
| TanStack Router | File-based routing |
| Vite | Development server and build tool |
| Tailwind CSS | Styling and responsive layouts |
| shadcn/ui | Reusable interface components |
| Lucide React | Icons |
| Vitest | Unit and component testing |
| Testing Library | Frontend testing |

---

## 3. Project Architecture

Moderation Studio follows a component-based frontend architecture.

```text
moderation-studio/
│
├── src/
│   ├── components/
│   │   ├── app/              # Application layout and shared components
│   │   └── ui/               # Reusable UI components
│   │
│   ├── hooks/                # Custom React hooks
│   │
│   ├── lib/                  # Utilities and validation logic
│   │
│   ├── routes/               # Application pages and routes
│   │
│   ├── services/             # Backend API integration
│   │
│   ├── test/                 # Frontend tests
│   │
│   ├── router.tsx            # Router configuration
│   └── main.tsx              # Application entry point
│
├── public/                   # Static assets
├── package.json              # Dependencies and scripts
├── vite.config.ts            # Vite configuration
├── vitest.config.ts          # Vitest configuration
└── README.md
```

---

## 4. Application Pages

The application includes the following main sections:

| Page | Description |
|---|---|
| Dashboard | Overview of moderation activity and platform indicators |
| Moderation | Submit text and images for AI analysis |
| History | Consult previous moderation analyses |
| Reviews | Review predictions and manage human annotations |
| Experiences | Explore model-related information and evaluation data |
| Settings | Access application configuration |

---

## 5. Backend Integration

The frontend communicates with the **Moderation Studio API**, developed using FastAPI.

The backend is responsible for:

- Receiving text and image submissions.
- Preprocessing multimodal inputs.
- Running AI model inference.
- Returning prediction probabilities and moderation decisions.
- Storing moderation analyses and review information.
- Managing human ground-truth annotations.
- Providing monitoring and model evaluation metrics.

### Communication Flow

```text
User
 │
 ▼
Moderation Studio
(React + TypeScript)
 │
 ▼
Frontend Services
 │
 ▼
FastAPI Backend
 │
 ├── Multimodal Model Inference
 │
 ├── Moderation and Review Management
 │
 ├── Ground-Truth Annotations
 │
 └── Monitoring and Evaluation
 │
 ▼
API Response
 │
 ▼
Frontend Results and Dashboard
```

The frontend does not execute the multimodal model directly. Model inference is handled by the backend API.

---

## 6. Prerequisites

Before running the application, make sure you have installed:

- Node.js (LTS version recommended)
- npm
- Git
- A running instance of the Moderation Studio FastAPI backend

---

## 7. Installation and Setup

### Clone the repository

```bash
git clone https://github.com/SaraBouguerra12/Automatisation-DataOps.git
cd Automatisation-DataOps/moderation-studio
```

### Install dependencies

```bash
npm install
```

### Configure environment variables

Create a `.env` file in the `moderation-studio/` directory.

Example:

```env
VITE_API_URL=http://localhost:8001
```

Use the actual backend URL configured in your environment. The variable name must match the one read by the frontend API service.

### Start the development server

```bash
npm run dev
```

Open the local URL displayed in the terminal.

---

## 8. Available Scripts

Run these commands from the `moderation-studio/` directory.

| Command | Description |
|---|---|
| `npm install` | Install project dependencies |
| `npm run dev` | Start the development server |
| `npm run build` | Build the application |
| `npm run lint` | Run ESLint |
| `npm run test` | Run the configured test suite |

Check `package.json` for the exact available scripts and additional commands.

---

## 9. Testing and Build

### Run tests

```bash
npm run test
```

### Run lint

```bash
npm run lint
```

### Build the application

```bash
npm run build
```

The production build validates and generates the frontend application for deployment.

---

## 10. Integration with the Main Platform

Moderation Studio is part of the **Automatisation-DataOps** project.

The complete platform combines:

- Multimodal Machine Learning for text and image moderation.
- CLIP-based multimodal representations.
- A fusion architecture for combining textual and visual information.
- FastAPI for model serving and backend operations.
- MLflow for experiment tracking and model management.
- Docker for containerization.
- Monitoring and evaluation capabilities.
- A React-based interface for moderation and human review.

For the complete architecture, backend setup, model evaluation, deployment instructions, and project documentation, see the [main repository README](../README.md).

---

## 11. Author

**Sarra Bouguerra**

Engineering Student — Data Science

GitHub: [@SaraBouguerra12](https://github.com/SaraBouguerra12)

---

## License

This project is part of an academic and engineering project. Refer to the main repository for licensing and usage information.

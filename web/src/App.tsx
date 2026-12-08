import { Navigate, Route, Routes, useParams } from 'react-router'
import { AppShell } from '@/components/AppShell'
import { AuthDialog } from '@/components/AuthDialog'
import { Toaster } from '@/components/ui/sonner'
import { TooltipProvider } from '@/components/ui/tooltip'
import { ChatProvider } from '@/hooks/useChat'
import { KBProvider, useKB } from '@/hooks/useKB'
import { ChatPage } from '@/pages/ChatPage'
import { DiagnosePage } from '@/pages/DiagnosePage'
import { KBSettingsPage } from '@/pages/KBSettingsPage'
import { KBsPage } from '@/pages/KBsPage'
import { LibraryPage } from '@/pages/LibraryPage'
import { SearchPage } from '@/pages/SearchPage'
import { SystemSettingsPage } from '@/pages/SystemSettingsPage'

function LegacyRedirect({ suffix = '' }: { suffix?: string }) {
  const { basePath } = useKB()
  return <Navigate to={`${basePath}${suffix}`} replace />
}

function LegacySessionRedirect() {
  const { basePath } = useKB()
  const { sessionId } = useParams()
  return <Navigate to={sessionId ? `${basePath}/c/${sessionId}` : basePath} replace />
}

export default function App() {
  return (
    <TooltipProvider delayDuration={300}>
      <KBProvider>
        <ChatProvider>
          <Routes>
            <Route element={<AppShell />}>
              <Route index element={<LegacyRedirect />} />
              <Route path="kbs" element={<KBsPage />} />
              <Route path="settings" element={<SystemSettingsPage />} />
              <Route path="library" element={<LegacyRedirect suffix="/library" />} />
              <Route path="diagnose" element={<LegacyRedirect suffix="/diagnose" />} />
              <Route path="c/:sessionId" element={<LegacySessionRedirect />} />

              <Route path="kb/:kbId" element={<ChatPage />} />
              <Route path="kb/:kbId/c/:sessionId" element={<ChatPage />} />
              <Route path="kb/:kbId/library" element={<LibraryPage />} />
              <Route path="kb/:kbId/search" element={<SearchPage />} />
              <Route path="kb/:kbId/diagnose" element={<DiagnosePage />} />
              <Route path="kb/:kbId/settings" element={<KBSettingsPage />} />

              <Route path="*" element={<LegacyRedirect />} />
            </Route>
          </Routes>
        </ChatProvider>
      </KBProvider>
      <AuthDialog />
      <Toaster position="top-center" />
    </TooltipProvider>
  )
}

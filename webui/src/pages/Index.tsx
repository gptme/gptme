import { type FC } from 'react';
import { useLocation, useParams } from 'react-router-dom';
import { MenuBar } from '@/components/MenuBar';
import MainLayout from '@/components/MainLayout';
import { chatConversationIdFromPathname } from '@/utils/routes';

interface Props {
  className?: string;
}

const Index: FC<Props> = () => {
  const { id } = useParams<{ id?: string }>();
  const { pathname } = useLocation();
  // Read the id from the raw pathname: the router's `id` param is already
  // decoded and has `%2F` rewritten to `/`, which corrupts ids containing a
  // literal `%XX` sequence.
  const conversationId = id ? (chatConversationIdFromPathname(pathname) ?? id) : undefined;

  return (
    <div className="flex h-dvh flex-col">
      <MenuBar showSidebarToggle />
      <MainLayout conversationId={conversationId} />
    </div>
  );
};

export default Index;

import React, { createContext, useContext, useState, useEffect, ReactNode } from 'react';
import { authAPI, User } from '../services/api';
import { toast } from '../hooks/use-toast';

interface AuthContextType {
  user: User | null;
  isAuthenticated: boolean;
  isLoading: boolean;
  login: (username: string, password: string) => Promise<boolean>;
  logout: () => Promise<void>;
}

const AuthContext = createContext<AuthContextType | undefined>(undefined);

export const useAuth = () => {
  const context = useContext(AuthContext);
  if (context === undefined) {
    throw new Error('useAuth must be used within an AuthProvider');
  }
  return context;
};

interface AuthProviderProps {
  children: ReactNode;
}

export const AuthProvider: React.FC<AuthProviderProps> = ({ children }) => {
  const [user, setUser] = useState<User | null>(null);
  const [isLoading, setIsLoading] = useState(true);

  const isAuthenticated = user !== null;

  // Check if user is already authenticated on app start
  useEffect(() => {
    const checkAuthStatus = async () => {
      try {
        setIsLoading(true);
        console.log('Checking authentication status...');
        const response = await authAPI.getCurrentUser();
        
        // Ensure we have a valid user object
        if (response?.user && typeof response.user === 'object') {
          setUser(response.user);
          console.log('User authenticated on startup:', response.user);
        } else {
          console.log('Invalid user response, treating as unauthenticated');
          setUser(null);
          localStorage.removeItem('isAuthenticated');
        }
      } catch (error: any) {
        // User is not authenticated
        console.log('User not authenticated on startup:', error.response?.status || error.message);
        setUser(null);
        // Clear any stale localStorage data
        localStorage.removeItem('isAuthenticated');
      } finally {
        setIsLoading(false);
      }
    };

    checkAuthStatus();
  }, []);

  // Add periodic auth check to handle session expiration
  useEffect(() => {
    if (!user) return;

    const checkAuthPeriodically = setInterval(async () => {
      try {
        await authAPI.getCurrentUser();
      } catch (error: any) {
        console.log('Session expired, logging out');
        setUser(null);
        toast({
          title: "Sessão expirada",
          description: "Faça login novamente",
          variant: "destructive",
        });
      }
    }, 5 * 60 * 1000); // Check every 5 minutes

    return () => clearInterval(checkAuthPeriodically);
  }, [user, toast]);

  const login = async (username: string, password: string): Promise<boolean> => {
    try {
      setIsLoading(true);
      console.log('Attempting login for:', username);
      
      const response = await authAPI.login(username, password);
      console.log('Login response:', response);
      
      if (response.success && response.user) {
        setUser(response.user);
        console.log('User set in context:', response.user);
        toast({
          title: "Login realizado com sucesso",
          description: `Bem-vindo, ${response.user.username}!`,
        });
        return true;
      } else {
        console.log('Login failed:', response);
        toast({
          title: "Erro no login",
          description: response.error || "Credenciais inválidas",
          variant: "destructive",
        });
        return false;
      }
    } catch (error: any) {
      console.error('Login error:', error);
      const errorMessage = error.response?.data?.error || "Erro de conexão com o servidor";
      toast({
        title: "Erro no login",
        description: errorMessage,
        variant: "destructive",
      });
      return false;
    } finally {
      setIsLoading(false);
    }
  };

  const logout = async (): Promise<void> => {
    try {
      // Clear local state IMMEDIATELY before API call
      setUser(null);
      setIsLoading(true);
      
      await authAPI.logout();
      console.log('Backend logout successful');
    } catch (error: any) {
      // Even if backend logout fails, keep local state cleared
      console.log('Backend logout failed, but keeping local state cleared:', error.response?.status);
    } finally {
      // Ensure state is cleared
      setUser(null);
      setIsLoading(false);
      localStorage.removeItem('isAuthenticated');
      
      toast({
        title: "Logout realizado",
        description: "Até logo!",
      });
    }
  };

  const value: AuthContextType = {
    user,
    isAuthenticated,
    isLoading,
    login,
    logout,
  };

  return (
    <AuthContext.Provider value={value}>
      {children}
    </AuthContext.Provider>
  );
}; 
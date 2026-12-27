import 'package:flutter/material.dart';

import 'ui/chat_screen.dart';

void main() {
  WidgetsFlutterBinding.ensureInitialized();
  runApp(const DoryApp());
}

class DoryApp extends StatelessWidget {
  const DoryApp({super.key});

  @override
  Widget build(BuildContext context) {
    final colorScheme = ColorScheme.fromSeed(
      seedColor: const Color(0xFF76B900),
      brightness: Brightness.dark,
      surface: const Color(0xFF0D1117),
    );

    return MaterialApp(
      title: 'Dory 2.0',
      debugShowCheckedModeBanner: false,
      themeMode: ThemeMode.dark,
      darkTheme: ThemeData(
        useMaterial3: true,
        colorScheme: colorScheme,
        scaffoldBackgroundColor: const Color(0xFF0B0E14),
        appBarTheme: const AppBarTheme(
          backgroundColor: Color(0xFF0D1117),
          elevation: 0,
          scrolledUnderElevation: 0,
        ),
      ),
      home: const ChatScreen(),
    );
  }
}

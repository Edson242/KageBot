package lab;

import dev.robocode.tankroyale.runner.*;
import java.nio.charset.StandardCharsets;
import java.nio.file.*;
import java.util.*;

public class Run {
    public static void main(String[] args) throws Exception {
        if (args.length < 7) {
            throw new IllegalArgumentException(
                "Usage: rounds repeats width height output.csv botDir enemyDir [enemyDir...]"
            );
        }
        int rounds = Integer.parseInt(args[0]);
        int repeats = Integer.parseInt(args[1]);
        int width = Integer.parseInt(args[2]);
        int height = Integer.parseInt(args[3]);
        if (rounds < 1 || repeats < 1 || width < 100 || height < 100) {
            throw new IllegalArgumentException("Invalid setup");
        }

        Path output = Path.of(args[4]).toAbsolutePath();
        Files.createDirectories(output.getParent());

        List<BotEntry> bots = new ArrayList<>();
        for (int i = 5; i < args.length; i++) {
            Path p = Path.of(args[i]).toAbsolutePath();
            if (!Files.isRegularFile(p.resolve(p.getFileName() + ".json"))) {
                throw new IllegalArgumentException("Missing bot metadata: " + p);
            }
            bots.add(BotEntry.of(p.toString()));
        }

        var setup = BattleSetup.classic(s -> {
            s.setNumberOfRounds(rounds);
            s.setArenaWidth(width);
            s.setArenaHeight(height);
        });

        try (
            var writer = Files.newBufferedWriter(output, StandardCharsets.UTF_8);
            var runner = BattleRunner.create(b -> b.embeddedServer())
        ) {
            writer.write("battle,rounds,width,height,rank,bot,version,total,survival,bullet_damage,ram_damage,first_places\n");
            for (int battle = 1; battle <= repeats; battle++) {
                var result = runner.runBattle(setup, bots);
                for (var bot : result.getResults()) {
                    String line = String.join(
                        ",",
                        String.valueOf(battle),
                        String.valueOf(result.getNumberOfRounds()),
                        String.valueOf(width),
                        String.valueOf(height),
                        String.valueOf(bot.getRank()),
                        csv(bot.getName()),
                        csv(bot.getVersion()),
                        String.valueOf(bot.getTotalScore()),
                        String.valueOf(bot.getSurvival()),
                        String.valueOf(bot.getBulletDamage()),
                        String.valueOf(bot.getRamDamage()),
                        String.valueOf(bot.getFirstPlaces())
                    );
                    writer.write(line);
                    writer.newLine();
                    System.out.println(line);
                }
                writer.flush();
            }
        }
    }

    static String csv(String s) {
        return "\"" + s.replace("\"", "\"\"") + "\"";
    }
}

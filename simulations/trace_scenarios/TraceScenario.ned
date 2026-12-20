// TRACE: one generic Veins/F2MD network for every city, so radio and application
// settings are identical across cities. Same as org.car2x.veins.nodes.Scenario,
// but SUMO is started per run by TraCIScenarioManagerForker (free port, own seed).
import org.car2x.veins.base.connectionManager.ConnectionManager;
import org.car2x.veins.base.modules.BaseWorldUtility;
import org.car2x.veins.modules.mobility.traci.TraCIScenarioManagerForker;
import org.car2x.veins.modules.obstacle.ObstacleControl;
import org.car2x.veins.modules.world.annotations.AnnotationManager;
import org.car2x.veins.nodes.Car;

network TraceScenario
{
    parameters:
        double playgroundSizeX @unit(m);
        double playgroundSizeY @unit(m);
        double playgroundSizeZ @unit(m);
    submodules:
        obstacles: ObstacleControl;
        annotations: AnnotationManager;
        connectionManager: ConnectionManager;
        world: BaseWorldUtility {
            parameters:
                playgroundSizeX = playgroundSizeX;
                playgroundSizeY = playgroundSizeY;
                playgroundSizeZ = playgroundSizeZ;
        }
        manager: TraCIScenarioManagerForker;
        node[0]: Car;
    connections allowunconnected:
}
